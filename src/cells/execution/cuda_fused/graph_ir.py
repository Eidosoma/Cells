"""Declarative, self-verifying graph IR for the fused CUDA chemical-mechanical backend.

Represents a coupled whole-cell chemical-mechanical-motor-field model as a flat,
immutable, JSON-serializable specification with:

- Species (internal biochemical species, internal/external boundary ports, and
  bulk physical pools),
- Reversible reactions with thermodynamically neutral kinetic modifiers (scaling
  forward and reverse rates identically),
- Active bioenergetic cycles with saturation kinetics and metabolic regulation,
- Buffered proton capacitor and multi-shaft rotary motor hydrodynamics,
- Runtime environmental field parameters (zero recompile across field geometries),
- Four neutral command policies including 16-knot piecewise degree-5 barycentric
  Chebyshev lookup,
- Counter-based Philox-4x32-10 tape specification and CPU reference generator,
- L2-aware batch chunking and multi-GPU shard planning,
- Independent vectorized CPU conservation and world free-energy auditing.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from decimal import Decimal
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from .hooks import (
    CooperativeRingJumpSpec,
    CoupledActivityLutSpec,
    DiscreteJumpSpec,
    StokesPivotSpec,
    SwitchRingSpec,
    array_sha256,
    extract_uncoupled_coop_direction_dL,
    verify_ion_readout_params,
)

SCHEMA_VERSION = "cells.cuda_fused.graph_ir/v1"

VALID_SPECIES_KINDS = ("internal", "port_internal", "port_external", "pool")
VALID_MODIFIER_KINDS = (
    "mass_action",
    "collective_gate",
    "rotor_direction_gate",
    "site_write_erase",
    "power_binding",
    "precursor_renewal",
)

# Standard 16-knot Chebyshev grid geometry across three log-concentration panels
DEFAULT_CHEBYSHEV_LO = 5.0
DEFAULT_CHEBYSHEV_BASE = 18.5
DEFAULT_CHEBYSHEV_HI = 32.0
DEFAULT_CHEBYSHEV_DEGREE = 5

# Philox-4x32-10 standard constants (Salmon et al. 2011)
_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85
_MASK32 = 0xFFFFFFFF


class PolicyMode(IntEnum):
    """Neutral motor command selection policies supported on GPU."""

    CLOSED_LOOP = 0
    FIXED_BASELINE = 1
    IMPOSED_SCHEDULE = 2
    CHEBYSHEV_LOOKUP = 3
    REVERSIBLE_MARK_SWITCH = 4
    IMPOSED_DIRECTION_TAPE = 5


_POLICY_STR_MAP: dict[str, PolicyMode] = {
    "closed_loop": PolicyMode.CLOSED_LOOP,
    "fixed_baseline": PolicyMode.FIXED_BASELINE,
    "baseline": PolicyMode.FIXED_BASELINE,
    "imposed": PolicyMode.IMPOSED_SCHEDULE,
    "imposed_schedule": PolicyMode.IMPOSED_SCHEDULE,
    "chebyshev": PolicyMode.CHEBYSHEV_LOOKUP,
    "chebyshev_lookup": PolicyMode.CHEBYSHEV_LOOKUP,
    "lookup": PolicyMode.CHEBYSHEV_LOOKUP,
    "reversible_mark_switch": PolicyMode.REVERSIBLE_MARK_SWITCH,
    "reversible_switch": PolicyMode.REVERSIBLE_MARK_SWITCH,
    "imposed_direction_tape": PolicyMode.IMPOSED_DIRECTION_TAPE,
    "direction_tape": PolicyMode.IMPOSED_DIRECTION_TAPE,
}


def parse_policy_mode(value: int | str | PolicyMode) -> PolicyMode:
    """Normalize an integer, PolicyMode, or neutral string into a PolicyMode."""
    if isinstance(value, PolicyMode):
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return PolicyMode(int(value))
    if isinstance(value, str):
        key = value.strip().lower()
        if key in _POLICY_STR_MAP:
            return _POLICY_STR_MAP[key]
    raise ValueError(f"Unsupported policy mode: {value!r}")


# ---------------------------------------------------------------------------
# Unified 4-tier recording contract (endpoint / study / viz / forensic)
# ---------------------------------------------------------------------------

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

DEFAULT_VIZ_CHANNELS: tuple[str, ...] = (
    "time_s",
    "x",
    "y",
    "z",
    "hx",
    "hy",
    "hz",
    "speed_um_s",
    "held_uM",
    "cw",
    "activity",
    "pmf_mV",
    "energy_ratio",
)


def _check_positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _check_positive_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return out


def _stable_logistic(z: float) -> float:
    """Overflow-safe IEEE-754 sigmoid matching CUDA ``logistic`` in ``common.cuh``."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def default_motor_bound_rate(base_entry: float, bias: float) -> float:
    """Compute the exact default motor proposal thinning bound (s^-1) from ``base_entry / bias``.

    Prevents 1-ULP IEEE-754 binary division shortfall on exact decimal ratios such as
    ``1.2 / 0.1 = 11.999999999999998 < 12.0`` while staying ``>= float(base_entry / bias)``
    so model proposals never exceed the thinning bound on host or device.
    """
    be = _check_positive_float(base_entry, "base_entry")
    bi = _check_positive_float(bias, "bias")
    raw = float(be / bi)
    exact_dec = float(Decimal(str(be)) / Decimal(str(bi)))
    return max(raw, exact_dec)


@dataclass(frozen=True)
class RecordingPolicy:
    """Validated 4-tier recording policy with ``recording='off' | 'viz' | 'full'`` aliases."""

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
                raise ValueError(f"recording must be one of {RECORDING_MODES}, got {raw_rec!r}")
            resolved_rec = raw_rec
            resolved_tier = RECORDING_TO_TIER[raw_rec]
        elif raw_rec is None:
            if type(raw_tier) is not str or raw_tier not in RECORDING_TIERS:
                raise ValueError(f"tier must be one of {RECORDING_TIERS}, got {raw_tier!r}")
            resolved_tier = raw_tier
            resolved_rec = TIER_TO_RECORDING[raw_tier]
        else:
            if type(raw_tier) is not str or raw_tier not in RECORDING_TIERS:
                raise ValueError(f"tier must be one of {RECORDING_TIERS}, got {raw_tier!r}")
            if type(raw_rec) is not str or raw_rec not in RECORDING_MODES:
                raise ValueError(f"recording must be one of {RECORDING_MODES}, got {raw_rec!r}")
            if TIER_TO_RECORDING[raw_tier] != raw_rec:
                raise ValueError(
                    f"Conflicting tier={raw_tier!r} and recording={raw_rec!r}: "
                    f"tier={raw_tier!r} corresponds to recording={TIER_TO_RECORDING[raw_tier]!r}"
                )
            resolved_tier = raw_tier
            resolved_rec = raw_rec

        object.__setattr__(self, "tier", resolved_tier)
        object.__setattr__(self, "recording", resolved_rec)

        if type(self.base_tier) is not str or self.base_tier not in BASE_TIERS:
            raise ValueError(f"base_tier must be one of {BASE_TIERS}, got {self.base_tier!r}")
        if resolved_tier in ("study", "forensic") and self.base_tier != "study":
            raise ValueError(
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
                raise ValueError(f"{flag_name} must be a bool")

        _check_positive_int(self.max_discrete_events_per_window, "max_discrete_events_per_window")

        if self.viz_stride is not None:
            _check_positive_int(self.viz_stride, "viz_stride")
            if resolved_tier != "viz":
                raise ValueError(
                    f"viz_stride is only valid with recording='viz' / tier='viz' "
                    f"(got tier={resolved_tier!r}, recording={resolved_rec!r})"
                )
        if self.viz_hz is not None:
            hz = _check_positive_float(self.viz_hz, "viz_hz")
            object.__setattr__(self, "viz_hz", hz)
            if resolved_tier != "viz":
                raise ValueError(
                    f"viz_hz is only valid with recording='viz' / tier='viz' "
                    f"(got tier={resolved_tier!r}, recording={resolved_rec!r})"
                )

        normalized_channels: tuple[str, ...] | None = None
        if self.viz_channels is not None:
            if resolved_tier != "viz":
                raise ValueError(
                    f"viz_channels is only valid with recording='viz' / tier='viz' "
                    f"(got tier={resolved_tier!r}, recording={resolved_rec!r})"
                )
            if isinstance(self.viz_channels, (str, bytes)) or not isinstance(
                self.viz_channels, Sequence
            ):
                raise ValueError("viz_channels must be a non-empty sequence of channel names")
            items = tuple(self.viz_channels)
            if not items or any(type(c) is not str or not c.strip() for c in items):
                raise ValueError("viz_channels must contain non-empty string channel names")
            if len(set(items)) != len(items):
                raise ValueError(f"viz_channels contains duplicate entries: {items!r}")
            normalized_channels = items
            object.__setattr__(self, "viz_channels", normalized_channels)

        if self.channel_mask is not None:
            if resolved_tier != "viz":
                raise ValueError(
                    f"channel_mask is only valid with recording='viz' / tier='viz' "
                    f"(got tier={resolved_tier!r}, recording={resolved_rec!r})"
                )
            if type(self.channel_mask) is int:
                if self.channel_mask <= 0:
                    raise ValueError(
                        f"Integer channel_mask must be a positive bitmask, "
                        f"got {self.channel_mask!r}"
                    )
            elif isinstance(self.channel_mask, Mapping):
                if not self.channel_mask:
                    raise ValueError("Mapping channel_mask cannot be empty")
                clean_mask: dict[str, bool] = {}
                for k, v in self.channel_mask.items():
                    if type(k) is not str or not k.strip():
                        raise ValueError(f"channel_mask key must be a non-empty string, got {k!r}")
                    if type(v) is not bool:
                        raise ValueError(
                            f"channel_mask[{k!r}] must be a bool, got {type(v).__name__}"
                        )
                    clean_mask[k] = v
                if not any(clean_mask.values()):
                    raise ValueError("channel_mask must enable at least one channel")
                if normalized_channels is not None:
                    disabled_conflict = [
                        c for c in normalized_channels if clean_mask.get(c) is False
                    ]
                    extra_enabled = [
                        c for c, on in clean_mask.items() if on and c not in normalized_channels
                    ]
                    if disabled_conflict or extra_enabled:
                        raise ValueError(
                            f"Conflicting viz_channels={normalized_channels!r} and "
                            f"channel_mask={clean_mask!r}"
                        )
                object.__setattr__(self, "channel_mask", MappingProxyType(clean_mask))
            else:
                raise ValueError(
                    "channel_mask must be a Mapping[str, bool] or positive int bitmask"
                )

        if self.accumulate_rotor_phases and resolved_tier in ("endpoint", "study"):
            raise ValueError(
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
        """Whether full reaction/cycle extent tracking and study audit checks run."""
        if self.tier == "endpoint":
            return False
        if self.tier == "viz":
            return self.base_tier == "study"
        return True


def resolve_recording_policy(
    policy: RecordingPolicy | None = None,
    *,
    tier: str | None = None,
    recording: str | None = None,
    base_tier: str | None = None,
    viz_stride: int | None = None,
    viz_hz: float | None = None,
    viz_channels: Sequence[str] | None = None,
    channel_mask: Mapping[str, bool] | int | None = None,
    accumulate_rotor_phases: bool | None = None,
    capture_discrete_events: bool | None = None,
) -> RecordingPolicy:
    """Normalize an optional ``RecordingPolicy`` plus keyword overrides, failing on conflicts."""
    if policy is not None:
        if not isinstance(policy, RecordingPolicy):
            raise ValueError(f"recording_policy must be a RecordingPolicy, got {type(policy)!r}")
        if tier is not None and tier != policy.tier:
            raise ValueError(
                f"Conflicting recording_policy.tier={policy.tier!r} and tier={tier!r}"
            )
        if recording is not None and recording != policy.recording:
            raise ValueError(
                f"Conflicting recording_policy.recording={policy.recording!r} "
                f"and recording={recording!r}"
            )
        if base_tier is not None and base_tier != policy.base_tier:
            raise ValueError(
                f"Conflicting recording_policy.base_tier={policy.base_tier!r} "
                f"and base_tier={base_tier!r}"
            )
        if viz_stride is not None and viz_stride != policy.viz_stride:
            raise ValueError("Conflicting viz_stride override on recording_policy")
        if viz_hz is not None and viz_hz != policy.viz_hz:
            raise ValueError("Conflicting viz_hz override on recording_policy")
        if viz_channels is not None and tuple(viz_channels) != policy.viz_channels:
            raise ValueError("Conflicting viz_channels override on recording_policy")
        if channel_mask is not None and channel_mask != policy.channel_mask:
            raise ValueError("Conflicting channel_mask override on recording_policy")
        if (
            accumulate_rotor_phases is not None
            and accumulate_rotor_phases != policy.accumulate_rotor_phases
        ):
            raise ValueError("Conflicting accumulate_rotor_phases override on recording_policy")
        if (
            capture_discrete_events is not None
            and capture_discrete_events != policy.capture_discrete_events
        ):
            raise ValueError("Conflicting capture_discrete_events override on recording_policy")
        return policy

    return RecordingPolicy(
        tier=tier,  # type: ignore[arg-type]
        recording=recording,  # type: ignore[arg-type]
        base_tier="study" if base_tier is None else base_tier,  # type: ignore[arg-type]
        viz_stride=viz_stride,
        viz_hz=viz_hz,
        viz_channels=None if viz_channels is None else tuple(viz_channels),
        channel_mask=channel_mask,
        accumulate_rotor_phases=(
            False if accumulate_rotor_phases is None else accumulate_rotor_phases
        ),
        capture_discrete_events=(
            True if capture_discrete_events is None else capture_discrete_events
        ),
    )


class WorldFieldMode(IntEnum):
    """Explicit environmental field geometry mode (matches ``common.cuh``)."""

    GAUSSIAN_PLUME = 0
    LOGISTIC_SLOPE = 1
    CONSTANT = 2


@dataclass(frozen=True)
class WorldFieldParams:
    """Runtime environmental field parameters (passed as kernel arg — zero recompile)."""

    name: str
    origin: int
    is_slope: bool
    offset: float
    scale: float
    velocity: float
    diff: float
    sigma: float
    c0: float
    floor: float
    amp: float
    base: float
    field_mode: WorldFieldMode | None = None

    def __post_init__(self) -> None:
        raw_mode = self.field_mode
        if raw_mode is None:
            resolved_mode = (
                WorldFieldMode.LOGISTIC_SLOPE if self.is_slope else WorldFieldMode.GAUSSIAN_PLUME
            )
        elif isinstance(raw_mode, WorldFieldMode):
            resolved_mode = raw_mode
        elif isinstance(raw_mode, (int, np.integer)) and not isinstance(raw_mode, bool):
            resolved_mode = WorldFieldMode(int(raw_mode))
        else:
            raise ValueError(f"Unsupported WorldFieldMode: {raw_mode!r}")

        if resolved_mode == WorldFieldMode.CONSTANT and self.is_slope:
            raise ValueError("WorldFieldMode.CONSTANT cannot set is_slope=True")
        if resolved_mode == WorldFieldMode.LOGISTIC_SLOPE and not self.is_slope:
            raise ValueError("WorldFieldMode.LOGISTIC_SLOPE requires is_slope=True")
        if resolved_mode == WorldFieldMode.GAUSSIAN_PLUME and self.is_slope:
            raise ValueError("WorldFieldMode.GAUSSIAN_PLUME cannot set is_slope=True")

        object.__setattr__(self, "field_mode", resolved_mode)

        for fname in (
            "offset",
            "scale",
            "velocity",
            "diff",
            "sigma",
            "c0",
            "floor",
            "amp",
            "base",
        ):
            val = getattr(self, fname)
            if isinstance(val, (bool, np.bool_)) or not isinstance(
                val, (int, float, np.integer, np.floating)
            ):
                raise ValueError(f"WorldFieldParams.{fname} must be a finite number, got {val!r}")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"WorldFieldParams.{fname} must be finite, got {val!r}")
            object.__setattr__(self, fname, fval)

        if not (self.base > 0.0 and self.floor > 0.0):
            raise ValueError(
                f"WorldFieldParams base and floor must be strictly positive, "
                f"got base={self.base!r}, floor={self.floor!r}"
            )
        if resolved_mode == WorldFieldMode.LOGISTIC_SLOPE:
            if not (self.scale > 0.0 and self.base >= self.floor):
                raise ValueError(
                    "logistic_slope requires scale > 0 and base >= floor > 0"
                )
        elif resolved_mode == WorldFieldMode.GAUSSIAN_PLUME:
            if not (self.sigma > 0.0 and self.diff >= 0.0 and self.amp >= 0.0):
                raise ValueError(
                    "gaussian_plume requires sigma > 0, diff >= 0, and amp >= 0"
                )

    @classmethod
    def constant_bath(
        cls, level_uM: float = 18.5, *, name: str = "constant_bath"
    ) -> WorldFieldParams:
        lvl = _check_positive_float(level_uM, "level_uM")
        return cls(
            name=name,
            origin=0,
            is_slope=False,
            offset=0.0,
            scale=1.0,
            velocity=0.0,
            diff=0.0,
            sigma=1.0,
            c0=0.0,
            floor=lvl,
            amp=0.0,
            base=lvl,
            field_mode=WorldFieldMode.CONSTANT,
        )

    @classmethod
    def logistic_slope(
        cls,
        *,
        offset: float = 0.0,
        scale: float = 1.0,
        base: float = 18.5,
        floor: float = 5.0,
        origin: int = 0,
        name: str = "logistic_slope",
    ) -> WorldFieldParams:
        if not (
            math.isfinite(float(offset))
            and math.isfinite(float(scale))
            and math.isfinite(float(base))
            and math.isfinite(float(floor))
            and float(scale) > 0.0
            and float(base) > 0.0
            and float(floor) > 0.0
            and float(base) >= float(floor)
        ):
            raise ValueError(
                "slope scale, base, and floor must be finite and positive with base >= floor"
            )
        return cls(
            name=name,
            origin=int(origin),
            is_slope=True,
            offset=float(offset),
            scale=float(scale),
            velocity=0.0,
            diff=0.0,
            sigma=1.0,
            c0=0.0,
            floor=float(floor),
            amp=0.0,
            base=float(base),
            field_mode=WorldFieldMode.LOGISTIC_SLOPE,
        )

    @classmethod
    def gaussian_plume(
        cls,
        *,
        offset: float = 0.0,
        scale: float = 1.0,
        velocity: float = 0.0,
        diff: float = 0.0,
        sigma: float = 64.0,
        c0: float = 0.0,
        floor: float = 5.0,
        amp: float = 1728.0,
        base: float = 18.5,
        origin: int = 0,
        name: str = "gaussian_plume",
    ) -> WorldFieldParams:
        if not (sigma > 0.0 and diff >= 0.0 and floor > 0.0 and base > 0.0 and amp >= 0.0):
            raise ValueError(
                "gaussian_plume requires positive sigma/floor/base and non-negative diff/amp"
            )
        return cls(
            name=name,
            origin=int(origin),
            is_slope=False,
            offset=float(offset),
            scale=float(scale),
            velocity=float(velocity),
            diff=float(diff),
            sigma=float(sigma),
            c0=float(c0),
            floor=float(floor),
            amp=float(amp),
            base=float(base),
            field_mode=WorldFieldMode.GAUSSIAN_PLUME,
        )

    def to_c_array(self) -> np.ndarray:
        """Pack into 10 float64s matching ``struct WorldFieldParams`` in ``common.cuh``."""
        assert self.field_mode is not None
        return np.array(
            [
                float(int(self.field_mode)),
                self.offset,
                self.scale,
                self.velocity,
                self.diff,
                self.sigma,
                self.c0,
                self.floor,
                self.amp,
                self.base,
            ],
            dtype=np.float64,
        )

    def eval_field_uM(
        self,
        x0: float,
        hx0: float,
        speed: float,
        exchange_dt: float,
        edge_s: float,
        sign: int,
    ) -> float:
        """Evaluate field concentration in uM (matches CUDA ``world_field_uM``)."""
        if self.field_mode == WorldFieldMode.CONSTANT:
            return float(self.base)
        if sign == 0:
            return float(self.base)
        loc = x0 + 0.5 * exchange_dt * hx0 * speed
        dist = self.offset + sign * loc
        if self.field_mode == WorldFieldMode.LOGISTIC_SLOPE:
            span = 2.0 * (self.base - self.floor)
            return self.floor + span * _stable_logistic(dist / (64.0 * self.scale))
        tm = edge_s + 0.5 * exchange_dt
        width = math.sqrt(self.sigma * self.sigma + 2.0 * self.diff * tm)
        dq = (dist - (self.c0 + self.velocity * tm)) / width
        return self.floor + self.amp * math.exp(-0.5 * dq * dq) / width


@dataclass(frozen=True, init=False)
class AdaptiveSubstepConfig:
    """Declarative adaptive initial-exchange and post-switch local sub-stepping controls.

    Accepts canonical fields ``(launch_double_first_exchange, post_switch_window_s,
    post_switch_substep_factor)`` as well as convenience keyword/property aliases
    ``launch_pair`` and ``post_switch_factor``.
    """

    launch_double_first_exchange: bool = False
    post_switch_window_s: float = 0.0
    post_switch_substep_factor: int = 1

    def __init__(
        self,
        launch_double_first_exchange: bool | None = None,
        post_switch_window_s: float = 0.0,
        post_switch_substep_factor: int | None = None,
        *,
        launch_pair: bool | None = None,
        post_switch_factor: int | None = None,
    ) -> None:
        if launch_double_first_exchange is not None and launch_pair is not None:
            if launch_double_first_exchange != launch_pair:
                raise ValueError(
                    "Conflicting launch_double_first_exchange and launch_pair arguments"
                )
            eff_launch = launch_double_first_exchange
        elif launch_double_first_exchange is not None:
            eff_launch = launch_double_first_exchange
        elif launch_pair is not None:
            eff_launch = launch_pair
        else:
            eff_launch = False

        if post_switch_substep_factor is not None and post_switch_factor is not None:
            if post_switch_substep_factor != post_switch_factor:
                raise ValueError(
                    "Conflicting post_switch_substep_factor and post_switch_factor arguments"
                )
            eff_factor = post_switch_substep_factor
        elif post_switch_substep_factor is not None:
            eff_factor = post_switch_substep_factor
        elif post_switch_factor is not None:
            eff_factor = post_switch_factor
        else:
            eff_factor = 1

        object.__setattr__(self, "launch_double_first_exchange", eff_launch)
        object.__setattr__(self, "post_switch_window_s", post_switch_window_s)
        object.__setattr__(self, "post_switch_substep_factor", eff_factor)

    @property
    def launch_pair(self) -> bool:
        return self.launch_double_first_exchange

    @property
    def post_switch_factor(self) -> int:
        return self.post_switch_substep_factor

    @property
    def is_active(self) -> bool:
        return bool(self.launch_double_first_exchange or self.post_switch_substep_factor > 1)

    def verify(self) -> tuple[str, ...]:
        """Validate adaptive sub-stepping fields fail-closed."""
        errors: list[str] = []
        if type(self.launch_double_first_exchange) is not bool:
            errors.append(
                "AdaptiveSubstepConfig.launch_double_first_exchange must be a bool, "
                f"got {type(self.launch_double_first_exchange).__name__}"
            )
        win = self.post_switch_window_s
        win_ok = (
            not isinstance(win, (bool, np.bool_))
            and isinstance(win, (int, float, np.integer, np.floating))
            and math.isfinite(float(win))
            and float(win) >= 0.0
        )
        if not win_ok:
            errors.append(
                "AdaptiveSubstepConfig.post_switch_window_s must be a finite non-negative float, "
                f"got {win!r}"
            )
        fac = self.post_switch_substep_factor
        fac_ok = (
            not isinstance(fac, (bool, np.bool_))
            and isinstance(fac, (int, np.integer))
            and 1 <= int(fac) <= 16
        )
        if not fac_ok:
            errors.append(
                "AdaptiveSubstepConfig.post_switch_substep_factor must be an integer in [1, 16], "
                f"got {fac!r}"
            )
        if win_ok and fac_ok:
            win_f = float(win)
            fac_i = int(fac)
            if fac_i > 1 and not (win_f > 0.0):
                errors.append(
                    "AdaptiveSubstepConfig.post_switch_substep_factor > 1 requires "
                    f"post_switch_window_s > 0.0 (got {win_f!r})"
                )
            if win_f > 0.0 and fac_i == 1:
                errors.append(
                    "AdaptiveSubstepConfig.post_switch_window_s > 0.0 requires "
                    f"post_switch_substep_factor > 1 (got {fac_i!r})"
                )
        return tuple(errors)

    def to_dict(self) -> dict[str, Any]:
        return {
            "launch_double_first_exchange": bool(self.launch_double_first_exchange),
            "post_switch_window_s": float(self.post_switch_window_s),
            "post_switch_substep_factor": int(self.post_switch_substep_factor),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> AdaptiveSubstepConfig:
        if not isinstance(payload, Mapping):
            raise ValueError("AdaptiveSubstepConfig payload must be a mapping")
        has_l_canon = "launch_double_first_exchange" in payload
        has_l_alias = "launch_pair" in payload
        has_f_canon = "post_switch_substep_factor" in payload
        has_f_alias = "post_switch_factor" in payload
        cfg = cls(
            launch_double_first_exchange=(
                payload["launch_double_first_exchange"] if has_l_canon else None
            ),
            post_switch_window_s=payload.get("post_switch_window_s", 0.0),
            post_switch_substep_factor=(
                payload["post_switch_substep_factor"] if has_f_canon else None
            ),
            launch_pair=payload["launch_pair"] if has_l_alias else None,
            post_switch_factor=payload["post_switch_factor"] if has_f_alias else None,
        )
        errs = cfg.verify()
        if errs:
            raise ValueError("Invalid AdaptiveSubstepConfig: " + "; ".join(errs))
        return cfg


@dataclass(frozen=True)
class SpeciesSpec:
    """Chemical species, boundary port, or bulk physical pool declaration."""

    id: int
    name: str
    kind: str
    valence: float
    mu0: float
    initial: float
    atoms: tuple[int, ...] = ()
    pool_map: int = -1


@dataclass(frozen=True)
class ModifierSpec:
    """Thermodynamically neutral kinetic modifier scaling fwd & rev identically."""

    kind: str = "mass_action"
    gate_id: int = 0
    team_class: int = -1
    direction: int = -1  # 0=write, 1=erase
    shaft: int = -1
    site_access: float = 1.0
    exponent: int = 1


@dataclass(frozen=True)
class ReactionSpec:
    """Reversible mass-action reaction with an optional neutral kinetic modifier."""

    id: int
    name: str
    reactants: tuple[int, ...]
    products: tuple[int, ...]
    k_fwd: float
    k_rev: float
    modifier: ModifierSpec = ModifierSpec()

    @property
    def max_molecularity(self) -> int:
        return max(len(self.reactants), len(self.products))


@dataclass(frozen=True)
class ActiveCycleSpec:
    """Active bioenergetic membrane/metabolic cycle coupled to bulk pools."""

    id: int
    name: str
    active: bool
    capacity: float
    drive0: float
    share: float
    charge_nu: float
    outside_activity: float
    inside_nu: tuple[tuple[int, float], ...]
    outside_nu: tuple[tuple[int, float], ...]
    saturation: tuple[tuple[int, float], ...]  # (sat_index, Km)
    regulation_slot: int = -1  # 0, 1, 2 or -1


@dataclass(frozen=True)
class PoolRoleBindings:
    """Neutral bulk-pool and active-cycle index bindings."""

    proton_pool: int
    buffer_pool: int
    field_pool: int
    redox_ox_pool: int
    redox_red_pool: int
    energy_high_pool: int
    energy_low_pool: int
    oxygen_pool: int
    reg_substrate_pool: int = -1
    reg_cycle_ids: tuple[int, int, int] = (-1, -1, -1)
    reg_u0: float = 1.0
    reg_v0: float = 1.0
    reg_weight: float = 0.0
    valve_low_cycle: int = -1
    valve_high_cycle: int = -1


@dataclass(frozen=True)
class SignalRoleBindings:
    """Neutral index bindings for internal signaling species and boundary ports."""

    ring_first: int = -1
    site_first: int = -1
    write_first: int = 0
    write_end: int = 0
    exchange_first: int = -1
    exchange_stride: int = 4
    renewal_rxn_id: int = -1
    binding_rxn_id: int = -1
    redox_ox_idx: int = -1
    redox_red_idx: int = -1
    proton_bound_idx: int = -1
    proton_free_idx: int = -1
    proton_port_idx: int = -1
    carrier_primary_idx: int = -1
    carrier_fallback_idx: int = -1
    ligand_bound_idx: int = -1
    ligand_team_class: int = 0
    pmf_team_class: int = 2
    donor_idx: int = -1
    byproduct_idx: int = -1
    erase_cosubstrate_idx: int = -1
    erase_product_idx: int = -1
    erase_enzyme_idx: int = -1
    binding_regulator_idx: int = -1
    energy_port_idx: int = -1
    reductant_port_idx: int = -1
    carbon_port_idx: int = -1
    field_port_idx: int = -1


@dataclass(frozen=True)
class BufferCapacitorParams:
    """Buffered proton equilibrium and membrane capacitor parameters."""

    v0: float
    voltage_scale: float
    thermal: float
    volume: float
    gibbs_scale: float
    kb_pJ: float
    capacitance: float
    ions: float
    kd: float
    buffer_total: float
    bath_pH: float
    leak_scale: float


@dataclass(frozen=True)
class MotorMechanicsParams:
    """Multi-shaft rotary motor and 3D run-and-tumble hydrodynamics parameters."""

    n_shafts: int
    angle: float
    attempt_s: float
    intermediate: float
    pause_factor: float
    base_entry: float
    bias: float
    diffusion: float
    release_fraction: float
    cw_access: float
    disrupt_tau: float
    recover_tau: float
    angle_gain: float
    prop_n0: float
    prop_fraction0: float
    prop_gain: float
    prop_limit: float
    prop_hill: float
    prop_rest_logit: float
    unit_to_uM: float
    bundle_enabled: bool
    cw_exchange_gate_enabled: bool
    motor_body: np.ndarray          # [n_shafts+1, 2, n_shafts]
    motor_gears: np.ndarray         # [n_shafts+1, n_shafts]
    grouped_resistance: np.ndarray  # [n_shafts+1, 2, 2]
    hydro_coupling: np.ndarray      # [n_shafts+1, n_shafts]
    fluid_coeffs: np.ndarray        # [4]


@dataclass(frozen=True)
class SignalingArrayParams:
    """Collective sensor-array, site-hypercube, and neutral-modifier parameters."""

    class_names: tuple[str, ...]
    class_site_counts: tuple[int, ...]
    setpoint: np.ndarray            # [n_classes]
    abundance: np.ndarray           # [n_classes]
    mixture: np.ndarray             # [n_classes, n_classes]
    chain_totals: np.ndarray        # [n_classes]
    mark_weight: np.ndarray         # [total_sites]
    mark_class: np.ndarray          # [total_sites] int32
    site_access: np.ndarray         # [2 * n_pairs]
    writing_class: np.ndarray       # [2 * n_pairs] int32
    demand: np.ndarray              # [4, total_sites]
    budget: np.ndarray              # [n_classes, 2]
    half_sat: np.ndarray            # [n_classes, 2]
    renewal_k: np.ndarray           # [3]
    renewal_ref: np.ndarray         # [3]
    # Scalar couplings
    energy_half: float
    basal_act: float
    rest_logit: float
    rest_carrier_fallback: float
    total_carrier_fallback: float
    rest_bound: float
    total_ligand_class: float
    rest_q: float
    rest_pmf: float
    team_gain: float
    site_logit: float
    engagement_logit: float
    carrier_report_logit: float
    redox_logit: float
    pmf_logit: float
    pmf_scale_mV: float
    rest_h: float
    rest_carrier_primary: float
    total_carrier_primary: float
    energy_redox_gain: float
    energy_proton_gain: float
    binding_ref: float
    write_k_act: float
    erase_k_act: float
    # Feature switches
    use_sensor_feedback: bool
    use_primary_carrier: bool
    finite_energy: bool
    workload_competition: bool
    renewal_enabled: bool
    activity_factor_enabled: bool
    power_binding_enabled: bool
    binding_exponent: int = 1
    # Hook A optional split electrical-logistic + bound-fraction membrane-ion readout
    ion_readout_mode: int = 0
    ion_readout_elec_ref: float = 0.5
    ion_readout_bound_ref: float = 0.5
    ion_readout_elec_weight: float = 1.0
    ion_readout_bound_weight: float = 0.0


# ---------------------------------------------------------------------------
# Piecewise degree-5 barycentric Chebyshev lookup table (16 knots)
# ---------------------------------------------------------------------------


def chebyshev_lobatto_knots(
    a: float, b: float, degree: int = DEFAULT_CHEBYSHEV_DEGREE
) -> tuple[float, ...]:
    """Return ``degree + 1`` log-Chebyshev-Lobatto knots on ``[a, b]`` with exact endpoints."""
    if not (a > 0.0 and b > a and degree >= 1):
        raise ValueError("Require 0 < a < b and degree >= 1")
    la, lb = math.log(a), math.log(b)
    pts = np.exp(0.5 * (la + lb) - np.cos(np.linspace(0.0, np.pi, degree + 1)) * 0.5 * (lb - la))
    pts[0] = a
    pts[-1] = b
    return tuple(float(x) for x in pts)


def build_chebyshev_grid(
    lo: float = DEFAULT_CHEBYSHEV_LO,
    base: float = DEFAULT_CHEBYSHEV_BASE,
    hi: float = DEFAULT_CHEBYSHEV_HI,
    degree: int = DEFAULT_CHEBYSHEV_DEGREE,
) -> tuple[float, ...]:
    """Build the 3-panel (16-knot for degree 5) piecewise log-Chebyshev grid."""
    if not (0.0 < lo < base < hi):
        raise ValueError("Require 0 < lo < base < hi")
    mid = math.sqrt(lo * base)
    return (
        chebyshev_lobatto_knots(lo, mid, degree)
        + chebyshev_lobatto_knots(mid, base, degree)[1:]
        + chebyshev_lobatto_knots(base, hi, degree)[1:]
    )


def barycentric_weights(degree: int = DEFAULT_CHEBYSHEV_DEGREE) -> np.ndarray:
    """Return Chebyshev-Lobatto barycentric weights ``[0.5, -1, 1, ..., 0.5*(-1)^d]``."""
    w = (-1.0) ** np.arange(degree + 1, dtype=np.float64)
    w[0] *= 0.5
    w[-1] *= 0.5
    return np.ascontiguousarray(w, dtype=np.float64)


@dataclass(frozen=True)
class ChebyshevPolicyTable:
    """Piecewise degree-5 log-odds barycentric Chebyshev command lookup table."""

    grid: np.ndarray      # [3*degree + 1] (16 for degree=5)
    nodes: np.ndarray     # [3*degree + 1] = log(grid)
    weights: np.ndarray   # [degree + 1]
    data: np.ndarray      # [n_knots, n_issues+1, n_shafts]
    values: np.ndarray    # [n_knots, n_issues+1, n_shafts] log-odds
    same: np.ndarray      # [n_issues+1, n_shafts] uint8/bool
    upper: float
    degree: int = DEFAULT_CHEBYSHEV_DEGREE

    @classmethod
    def from_samples(
        cls,
        samples_by_level: Mapping[float, np.ndarray],
        upper: float,
        *,
        grid: Sequence[float] | None = None,
        degree: int = DEFAULT_CHEBYSHEV_DEGREE,
    ) -> ChebyshevPolicyTable:
        """Construct a verified lookup table from constant-bath trajectory proposals."""
        g_tuple = (
            build_chebyshev_grid(degree=degree)
            if grid is None
            else tuple(float(x) for x in grid)
        )
        expected_knots = 3 * degree + 1
        if len(g_tuple) != expected_knots:
            raise ValueError(
                f"Expected {expected_knots} knots for degree {degree}, got {len(g_tuple)}"
            )
        if set(samples_by_level.keys()) != set(g_tuple):
            raise ValueError("samples_by_level keys must match the Chebyshev knot grid exactly")
        up = float(upper)
        data = np.ascontiguousarray(
            np.stack([samples_by_level[k] for k in g_tuple], axis=0), dtype=np.float64
        )
        if (
            data.ndim != 3
            or data.shape[1] < 2
            or data.shape[2] < 1
            or not math.isfinite(up)
            or not np.all(np.isfinite(data))
            or not np.all((data > 0.0) & (data < up))
            or not np.all(data[:, 0, :] == data[0, 0, :])
        ):
            raise ValueError("Invalid Chebyshev calibration samples or mismatched initial issue")
        p = data / up
        if not np.all((p > 0.0) & (p < 1.0)):
            raise ValueError("Calibration proposals out of open (0, upper) interval")
        values = np.ascontiguousarray(np.log(p) - np.log1p(-p), dtype=np.float64)
        same = np.ascontiguousarray(
            np.all(data == data[0], axis=0).astype(np.uint8), dtype=np.uint8
        )
        grid_arr = np.ascontiguousarray(g_tuple, dtype=np.float64)
        nodes_arr = np.ascontiguousarray(np.log(grid_arr), dtype=np.float64)
        weights_arr = barycentric_weights(degree)
        return cls(
            grid=grid_arr,
            nodes=nodes_arr,
            weights=weights_arr,
            data=data,
            values=values,
            same=same,
            upper=up,
            degree=int(degree),
        )

    def eval_issue(self, issue_idx: int, level_uM: float) -> np.ndarray:
        """Evaluate the barycentric log-odds interpolant at ``(issue_idx, level_uM)``."""
        j = int(issue_idx)
        g = float(level_uM)
        if not (0 <= j < self.data.shape[1] and self.grid[0] <= g <= self.grid[-1]):
            raise ValueError(
                f"Lookup query out of bounds: issue={j}, level={g} "
                f"not in [{self.grid[0]}, {self.grid[-1]}]"
            )
        i = bisect_left(self.grid.tolist(), g)
        if i < len(self.grid) and g == float(self.grid[i]):
            return self.data[i, j].copy()
        a = ((max(i - 1, 0)) // self.degree) * self.degree
        a = min(a, len(self.grid) - self.degree - 1)
        lg = math.log(g)
        delta = lg - self.nodes[a : a + self.degree + 1]
        if not np.all(delta != 0.0):
            return self.data[a + int(np.argmin(np.abs(delta))), j].copy()
        w = self.weights / delta
        y = (w / np.sum(w)) @ self.values[a : a + self.degree + 1, j]
        # Overflow-safe logistic (avoids exp overflow warnings on extreme negative logits)
        sig = np.empty_like(y, dtype=np.float64)
        pos = y >= 0.0
        sig[pos] = 1.0 / (1.0 + np.exp(-y[pos]))
        ez = np.exp(y[~pos])
        sig[~pos] = ez / (1.0 + ez)
        out = np.where(self.same[j].astype(bool), self.data[0, j], self.upper * sig)
        return np.ascontiguousarray(out, dtype=np.float64)

    def eval_path(self, levels_uM: Sequence[float] | np.ndarray) -> np.ndarray:
        """Evaluate across every issue along a trajectory's bath-level sequence."""
        lv = np.asarray(levels_uM, dtype=np.float64)
        if lv.shape != (self.data.shape[1],):
            raise ValueError(f"Expected {self.data.shape[1]} levels, got shape {lv.shape}")
        return np.stack([self.eval_issue(j, float(lv[j])) for j in range(len(lv))], axis=0)


# ---------------------------------------------------------------------------
# Counter-based Philox-4x32-10 tape specification & CPU reference generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhiloxTapeSpec:
    """Parameters for deterministic on-GPU / CPU Philox-4x32-10 event tape generation."""

    bound_rate_s: float = 12.0
    mean_cw_duration_s: float = 0.14
    mean_turn_angle_rad: float = 1.05
    turn_angle_spread_rad: float = 0.35
    noise_sigma: float = 0.0
    noise_tau_s: float = 0.0
    issue_dt_s: float = 0.0125
    n_shafts: int = 5
    max_marks_per_shaft: int = 2048
    exit_bound_rate_s: float | None = None

    def __post_init__(self) -> None:
        for fname in (
            "bound_rate_s",
            "mean_cw_duration_s",
            "mean_turn_angle_rad",
            "turn_angle_spread_rad",
            "noise_sigma",
            "noise_tau_s",
            "issue_dt_s",
        ):
            val = getattr(self, fname)
            if isinstance(val, (bool, np.bool_)) or not isinstance(
                val, (int, float, np.integer, np.floating)
            ):
                raise ValueError(f"PhiloxTapeSpec.{fname} must be a finite number, got {val!r}")
            if not math.isfinite(float(val)):
                raise ValueError(f"PhiloxTapeSpec.{fname} must be finite, got {val!r}")
        if not (self.bound_rate_s >= 0.0 and self.mean_cw_duration_s > 0.0):
            raise ValueError("bound_rate_s must be >= 0 and mean_cw_duration_s > 0")
        if not (self.issue_dt_s > 0.0 and self.n_shafts >= 1 and self.max_marks_per_shaft >= 2):
            raise ValueError("Invalid PhiloxTapeSpec dimensions")
        if not (self.noise_sigma >= 0.0 and self.noise_tau_s >= 0.0):
            raise ValueError("noise_sigma and noise_tau_s must be non-negative")
        if self.exit_bound_rate_s is not None:
            eb = self.exit_bound_rate_s
            if isinstance(eb, (bool, np.bool_)) or not isinstance(
                eb, (int, float, np.integer, np.floating)
            ):
                raise ValueError(
                    f"PhiloxTapeSpec.exit_bound_rate_s must be a finite positive float or None, "
                    f"got {eb!r}"
                )
            ebf = float(eb)
            if not (math.isfinite(ebf) and ebf > 0.0):
                raise ValueError(
                    f"PhiloxTapeSpec.exit_bound_rate_s must be finite and > 0.0, got {eb!r}"
                )
            object.__setattr__(self, "exit_bound_rate_s", ebf)


def philox4x32_10(
    c0: int,
    c1: int,
    c2: int,
    c3: int,
    k0: int,
    k1: int,
) -> tuple[int, int, int, int]:
    """Exact 10-round Philox-4x32 counter-based PRNG matching CUDA ``philox4x32_10``."""
    x0, x1, x2, x3 = c0 & _MASK32, c1 & _MASK32, c2 & _MASK32, c3 & _MASK32
    rk0, rk1 = k0 & _MASK32, k1 & _MASK32
    for _ in range(10):
        p0 = _PHILOX_M0 * x0
        p1 = _PHILOX_M1 * x2
        hi0, lo0 = (p0 >> 32) & _MASK32, p0 & _MASK32
        hi1, lo1 = (p1 >> 32) & _MASK32, p1 & _MASK32
        x0, x1, x2, x3 = (hi1 ^ x1 ^ rk0) & _MASK32, lo1, (hi0 ^ x3 ^ rk1) & _MASK32, lo0
        rk0 = (rk0 + _PHILOX_W0) & _MASK32
        rk1 = (rk1 + _PHILOX_W1) & _MASK32
    return x0, x1, x2, x3


def philox_u01(u0: int, u1: int) -> float:
    """Convert two uint32 words to a strictly-in-(0, 1) 53-bit IEEE-754 float64."""
    bits53 = (((u0 & _MASK32) << 32) | (u1 & _MASK32)) >> 11
    return (float(bits53) + 0.5) * (2.0**-53)


class PrecomputedTapes(tuple):
    """Tagged precomputed Philox tapes carrying bounds, ``event_mode``, and clock/shaft metadata.

    Supports both legacy tuple unpacking (4-tuple from CPU Philox or 5-tuple with
    ``kernel_ms`` from GPU Philox) and dict-style access (``tapes["bound_rate_s"]``,
    ``tapes["exit_bound_rate_s"]`` — always preserved even when ``None`` —
    ``tapes["event_mode"]``, ``tapes["n_shafts"]``, ``tapes["issue_dt_s"]``,
    ``tapes["n_issues"]``, ``tapes["duration_s"]``, ``tapes["headings"]``,
    ``tapes["marks"]``, ``tapes["kicks"]``, ``tapes["noise"]``, ``dict(tapes)``).
    """

    bound_rate_s: float
    exit_bound_rate_s: float | None
    event_mode: str
    n_shafts: int | None
    issue_dt_s: float | None
    n_issues: int | None
    duration_s: float | None
    kernel_ms: float | None

    def __new__(
        cls,
        headings: np.ndarray,
        marks: list[np.ndarray],
        kicks: np.ndarray,
        noise: np.ndarray,
        *,
        bound_rate_s: float,
        exit_bound_rate_s: float | None = None,
        event_mode: str | None = None,
        n_shafts: int | None = None,
        issue_dt_s: float | None = None,
        n_issues: int | None = None,
        duration_s: float | None = None,
        kernel_ms: float | None = None,
    ) -> PrecomputedTapes:
        if isinstance(bound_rate_s, (bool, np.bool_)) or not isinstance(
            bound_rate_s, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"PrecomputedTapes bound_rate_s must be a finite non-negative float, "
                f"got {bound_rate_s!r}"
            )
        br = float(bound_rate_s)
        if not (math.isfinite(br) and br >= 0.0):
            raise ValueError(
                f"PrecomputedTapes bound_rate_s must be finite and non-negative, "
                f"got {bound_rate_s!r}"
            )
        ebr: float | None = None
        if exit_bound_rate_s is not None:
            if isinstance(exit_bound_rate_s, (bool, np.bool_)) or not isinstance(
                exit_bound_rate_s, (int, float, np.integer, np.floating)
            ):
                raise ValueError(
                    f"PrecomputedTapes exit_bound_rate_s must be a finite positive float or None, "
                    f"got {exit_bound_rate_s!r}"
                )
            ebr_f = float(exit_bound_rate_s)
            if not (math.isfinite(ebr_f) and ebr_f > 0.0):
                raise ValueError(
                    f"PrecomputedTapes exit_bound_rate_s must be finite and > 0.0, "
                    f"got {exit_bound_rate_s!r}"
                )
            ebr = ebr_f

        inferred_mode = "reversible" if ebr is not None else "baseline"
        if event_mode is None:
            eff_mode = inferred_mode
        else:
            if not isinstance(event_mode, str) or event_mode not in ("baseline", "reversible"):
                raise ValueError(
                    f"PrecomputedTapes event_mode must be 'baseline' or 'reversible', "
                    f"got {event_mode!r}"
                )
            if event_mode != inferred_mode:
                raise ValueError(
                    f"PrecomputedTapes event_mode={event_mode!r} contradicts "
                    f"exit_bound_rate_s={ebr!r} (expected {inferred_mode!r})"
                )
            eff_mode = event_mode

        eff_ns: int | None = None
        if n_shafts is not None:
            if isinstance(n_shafts, (bool, np.bool_)) or not isinstance(
                n_shafts, (int, np.integer)
            ):
                raise ValueError(
                    f"PrecomputedTapes n_shafts must be a positive integer, got {n_shafts!r}"
                )
            eff_ns = int(n_shafts)
            if eff_ns < 1:
                raise ValueError(f"PrecomputedTapes n_shafts must be >= 1, got {n_shafts!r}")

        eff_dt: float | None = None
        if issue_dt_s is not None:
            if isinstance(issue_dt_s, (bool, np.bool_)) or not isinstance(
                issue_dt_s, (int, float, np.integer, np.floating)
            ):
                raise ValueError(
                    f"PrecomputedTapes issue_dt_s must be a finite positive float, "
                    f"got {issue_dt_s!r}"
                )
            dt_f = float(issue_dt_s)
            if not (math.isfinite(dt_f) and dt_f > 0.0):
                raise ValueError(
                    f"PrecomputedTapes issue_dt_s must be finite and > 0.0, got {issue_dt_s!r}"
                )
            eff_dt = dt_f

        k_arr = np.asarray(kicks)
        inferred_issues = int(k_arr.shape[1]) if k_arr.ndim == 2 and k_arr.shape[1] >= 1 else None
        eff_issues: int | None
        if n_issues is not None:
            if isinstance(n_issues, (bool, np.bool_)) or not isinstance(
                n_issues, (int, np.integer)
            ):
                raise ValueError(
                    f"PrecomputedTapes n_issues must be a positive integer, got {n_issues!r}"
                )
            eff_issues = int(n_issues)
            if eff_issues < 1:
                raise ValueError(f"PrecomputedTapes n_issues must be >= 1, got {n_issues!r}")
            if inferred_issues is not None and eff_issues != inferred_issues:
                raise ValueError(
                    f"PrecomputedTapes n_issues={eff_issues} disagrees with kicks shape "
                    f"{k_arr.shape}"
                )
        else:
            eff_issues = inferred_issues

        eff_dur: float | None = None
        if duration_s is not None:
            if isinstance(duration_s, (bool, np.bool_)) or not isinstance(
                duration_s, (int, float, np.integer, np.floating)
            ):
                raise ValueError(
                    f"PrecomputedTapes duration_s must be a finite positive float, "
                    f"got {duration_s!r}"
                )
            dur_f = float(duration_s)
            if not (math.isfinite(dur_f) and dur_f > 0.0):
                raise ValueError(
                    f"PrecomputedTapes duration_s must be finite and > 0.0, got {duration_s!r}"
                )
            if eff_issues is not None and eff_dt is not None:
                exp_dur = float(eff_issues) * eff_dt
                if not math.isclose(dur_f, exp_dur, rel_tol=1.0e-9, abs_tol=1.0e-12):
                    raise ValueError(
                        f"PrecomputedTapes duration_s={dur_f!r} disagrees with "
                        f"n_issues * issue_dt_s = {exp_dur!r}"
                    )
            eff_dur = dur_f
        elif eff_issues is not None and eff_dt is not None:
            eff_dur = float(eff_issues) * eff_dt

        items: tuple[Any, ...]
        if kernel_ms is not None:
            kms: float | None = float(kernel_ms)
            items = (headings, marks, kicks, noise, kms)
        else:
            kms = None
            items = (headings, marks, kicks, noise)
        obj = super().__new__(cls, items)
        obj.bound_rate_s = br
        obj.exit_bound_rate_s = ebr
        obj.event_mode = eff_mode
        obj.n_shafts = eff_ns
        obj.issue_dt_s = eff_dt
        obj.n_issues = eff_issues
        obj.duration_s = eff_dur
        obj.kernel_ms = kms
        return obj

    def __getnewargs_ex__(self) -> tuple[tuple[Any, ...], dict[str, Any]]:
        return (
            (self.headings, self.marks, self.kicks, self.noise),
            {
                "bound_rate_s": self.bound_rate_s,
                "exit_bound_rate_s": self.exit_bound_rate_s,
                "event_mode": self.event_mode,
                "n_shafts": self.n_shafts,
                "issue_dt_s": self.issue_dt_s,
                "n_issues": self.n_issues,
                "duration_s": self.duration_s,
                "kernel_ms": self.kernel_ms,
            },
        )

    @property
    def headings(self) -> np.ndarray:
        return super().__getitem__(0)

    @property
    def marks(self) -> list[np.ndarray]:
        return super().__getitem__(1)

    @property
    def kicks(self) -> np.ndarray:
        return super().__getitem__(2)

    @property
    def noise(self) -> np.ndarray:
        return super().__getitem__(3)

    @property
    def issue_hz(self) -> float | None:
        return None if self.issue_dt_s is None else (1.0 / float(self.issue_dt_s))

    @property
    def clock_hz(self) -> float | None:
        return self.issue_hz

    def _key_map(self) -> dict[str, Any]:
        # Always preserve exit_bound_rate_s (even when None) and event_mode so converting
        # a baseline tape to a dict never drops its unidirectional tag.
        out: dict[str, Any] = {
            "headings": self.headings,
            "marks": self.marks,
            "kicks": self.kicks,
            "noise": self.noise,
            "bound_rate_s": self.bound_rate_s,
            "exit_bound_rate_s": self.exit_bound_rate_s,
            "event_mode": self.event_mode,
        }
        if self.n_shafts is not None:
            out["n_shafts"] = self.n_shafts
        if self.issue_dt_s is not None:
            out["issue_dt_s"] = self.issue_dt_s
        if self.n_issues is not None:
            out["n_issues"] = self.n_issues
        if self.duration_s is not None:
            out["duration_s"] = self.duration_s
        if self.kernel_ms is not None:
            out["kernel_ms"] = self.kernel_ms
        return out

    def keys(self) -> tuple[str, ...]:
        ks = [
            "headings",
            "marks",
            "kicks",
            "noise",
            "bound_rate_s",
            "exit_bound_rate_s",
            "event_mode",
        ]
        if self.n_shafts is not None:
            ks.append("n_shafts")
        if self.issue_dt_s is not None:
            ks.append("issue_dt_s")
        if self.n_issues is not None:
            ks.append("n_issues")
        if self.duration_s is not None:
            ks.append("duration_s")
        if self.kernel_ms is not None:
            ks.append("kernel_ms")
        return tuple(ks)

    def values(self) -> tuple[Any, ...]:
        m = self._key_map()
        return tuple(m[k] for k in self.keys())

    def items(self) -> tuple[tuple[str, Any], ...]:
        m = self._key_map()
        return tuple((k, m[k]) for k in self.keys())

    def to_dict(self) -> dict[str, Any]:
        return self._key_map()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PrecomputedTapes:
        """Reconstruct a tagged ``PrecomputedTapes`` from a ``to_dict()`` mapping."""
        if not isinstance(payload, Mapping):
            raise ValueError("PrecomputedTapes.from_dict requires a mapping")
        for req in ("headings", "marks", "kicks", "noise", "bound_rate_s"):
            if req not in payload or payload[req] is None:
                raise ValueError(f"PrecomputedTapes.from_dict missing required key {req!r}")
        return cls(
            np.ascontiguousarray(payload["headings"], dtype=np.float64),
            [np.ascontiguousarray(m, dtype=np.float64) for m in payload["marks"]],
            np.ascontiguousarray(payload["kicks"], dtype=np.float64),
            np.ascontiguousarray(payload["noise"], dtype=np.float64),
            bound_rate_s=float(payload["bound_rate_s"]),
            exit_bound_rate_s=payload.get("exit_bound_rate_s"),
            event_mode=payload.get("event_mode"),
            n_shafts=payload.get("n_shafts"),
            issue_dt_s=payload.get("issue_dt_s"),
            n_issues=payload.get("n_issues"),
            duration_s=payload.get("duration_s"),
            kernel_ms=payload.get("kernel_ms"),
        )

    def get(self, key: str, default: Any = None) -> Any:
        return self._key_map().get(key, default)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, str):
            return item in self.keys()
        return super().__contains__(item)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            m = self._key_map()
            if key in m:
                return m[key]
            raise KeyError(key)
        return super().__getitem__(key)

    def select(self, indices: Sequence[int] | np.ndarray) -> PrecomputedTapes:
        """Return a new tagged ``PrecomputedTapes`` sliced along batch ``indices``."""
        idx = np.asarray(indices, dtype=np.int64)
        return PrecomputedTapes(
            np.ascontiguousarray(self.headings[idx], dtype=np.float64),
            [self.marks[int(i)] for i in idx],
            np.ascontiguousarray(self.kicks[idx], dtype=np.float64),
            np.ascontiguousarray(self.noise[idx], dtype=np.float64),
            bound_rate_s=self.bound_rate_s,
            exit_bound_rate_s=self.exit_bound_rate_s,
            event_mode=self.event_mode,
            n_shafts=self.n_shafts,
            issue_dt_s=self.issue_dt_s,
            n_issues=self.n_issues,
            duration_s=self.duration_s,
        )

    @classmethod
    def concat(cls, bundles: Sequence[PrecomputedTapes]) -> PrecomputedTapes:
        """Concatenate tagged ``PrecomputedTapes`` bundles requiring matching metadata."""
        if not bundles:
            raise ValueError("PrecomputedTapes.concat requires at least one bundle")
        b0 = bundles[0]
        br = float(b0.bound_rate_s)
        ebr = b0.exit_bound_rate_s
        for idx, b in enumerate(bundles[1:], start=1):
            if float(b.bound_rate_s) != br:
                raise ValueError(
                    f"Contradictory bound_rate_s across concatenated tapes: "
                    f"bundles[0]={br!r} vs bundles[{idx}]={b.bound_rate_s!r}"
                )
            if b.exit_bound_rate_s != ebr:
                raise ValueError(
                    f"Contradictory exit_bound_rate_s across concatenated tapes: "
                    f"bundles[0]={ebr!r} vs bundles[{idx}]={b.exit_bound_rate_s!r}"
                )
            if b.event_mode != b0.event_mode:
                raise ValueError(
                    f"Contradictory event_mode across concatenated tapes: "
                    f"bundles[0]={b0.event_mode!r} vs bundles[{idx}]={b.event_mode!r}"
                )
            if b.n_shafts != b0.n_shafts:
                raise ValueError(
                    f"Contradictory n_shafts across concatenated tapes: "
                    f"bundles[0]={b0.n_shafts!r} vs bundles[{idx}]={b.n_shafts!r}"
                )
            if b.issue_dt_s != b0.issue_dt_s:
                raise ValueError(
                    f"Contradictory issue_dt_s across concatenated tapes: "
                    f"bundles[0]={b0.issue_dt_s!r} vs bundles[{idx}]={b.issue_dt_s!r}"
                )
            if b.n_issues != b0.n_issues:
                raise ValueError(
                    f"Contradictory n_issues across concatenated tapes: "
                    f"bundles[0]={b0.n_issues!r} vs bundles[{idx}]={b.n_issues!r}"
                )
            if b.duration_s != b0.duration_s:
                raise ValueError(
                    f"Contradictory duration_s across concatenated tapes: "
                    f"bundles[0]={b0.duration_s!r} vs bundles[{idx}]={b.duration_s!r}"
                )
        return cls(
            np.ascontiguousarray(np.concatenate([b.headings for b in bundles], axis=0)),
            [m for b in bundles for m in b.marks],
            np.ascontiguousarray(np.concatenate([b.kicks for b in bundles], axis=0)),
            np.ascontiguousarray(np.concatenate([b.noise for b in bundles], axis=0)),
            bound_rate_s=br,
            exit_bound_rate_s=ebr,
            event_mode=b0.event_mode,
            n_shafts=b0.n_shafts,
            issue_dt_s=b0.issue_dt_s,
            n_issues=b0.n_issues,
            duration_s=b0.duration_s,
        )


def philox_initial_headings(keys: Sequence[int] | np.ndarray) -> np.ndarray:
    """Compute exact Philox-4x32-10 stream-0 unit initial headings ``[B, 3]`` for ``keys``."""
    keys_arr = np.asarray(keys, dtype=np.uint64)
    if keys_arr.ndim != 1 or len(keys_arr) == 0:
        raise ValueError("keys must be a non-empty 1D sequence")
    two_pi = 2.0 * math.pi
    headings = np.empty((len(keys_arr), 3), dtype=np.float64)
    for b in range(len(keys_arr)):
        key64 = int(keys_arr[b])
        k0 = key64 & _MASK32
        k1 = (key64 >> 32) & _MASK32
        r0, r1, r2, r3 = philox4x32_10(0, 0, 0, 0, k0, k1)
        hz = 2.0 * philox_u01(r0, r1) - 1.0
        rad = math.sqrt(max(0.0, 1.0 - hz * hz))
        phi = two_pi * philox_u01(r2, r3)
        headings[b, 0] = rad * math.cos(phi)
        headings[b, 1] = rad * math.sin(phi)
        headings[b, 2] = hz
    return headings


def generate_tapes_philox_cpu(
    keys: Sequence[int] | np.ndarray,
    seconds: float,
    spec: PhiloxTapeSpec | None = None,
) -> PrecomputedTapes:
    """Reference CPU Philox-4x32-10 tape generator matching GPU ``cells_cf_generate_tapes``."""
    if spec is None:
        spec = PhiloxTapeSpec()
    sec = float(seconds)
    if not (math.isfinite(sec) and sec > 0.0):
        raise ValueError(f"seconds must be finite and positive, got {seconds!r}")
    keys_arr = np.asarray(keys, dtype=np.uint64)
    if keys_arr.ndim != 1 or len(keys_arr) == 0:
        raise ValueError("keys must be a non-empty 1D sequence")
    B = len(keys_arr)
    n_issues = int(round(sec / spec.issue_dt_s))
    if n_issues <= 0:
        raise ValueError(f"seconds={seconds!r} yields non-positive n_issues={n_issues}")
    horizon = n_issues * spec.issue_dt_s
    two_pi = 2.0 * math.pi

    headings = np.empty((B, 3), dtype=np.float64)
    kicks = np.empty((B, n_issues), dtype=np.float64)
    noise = np.empty((B, n_issues + 1), dtype=np.float64)
    marks_list: list[np.ndarray] = []

    rho = math.exp(-spec.issue_dt_s / spec.noise_tau_s) if spec.noise_tau_s > 0.0 else 0.0
    innov_scale = spec.noise_sigma * math.sqrt(max(0.0, 1.0 - rho * rho))
    total_marks = 0

    for b in range(B):
        key64 = int(keys_arr[b])
        k0 = key64 & _MASK32
        k1 = (key64 >> 32) & _MASK32

        # Stream 0: isotropic 3D initial heading
        r0, r1, r2, r3 = philox4x32_10(0, 0, 0, 0, k0, k1)
        u_z = philox_u01(r0, r1)
        u_phi = philox_u01(r2, r3)
        hz = 2.0 * u_z - 1.0
        rad = math.sqrt(max(0.0, 1.0 - hz * hz))
        phi = two_pi * u_phi
        headings[b, 0] = rad * math.cos(phi)
        headings[b, 1] = rad * math.sin(phi)
        headings[b, 2] = hz

        # Stream 1: rotational diffusion kick azimuths
        for i in range(n_issues):
            a0, a1, _, _ = philox4x32_10(i, 0, 0, 1, k0, k1)
            kicks[b, i] = two_pi * philox_u01(a0, a1)

        # Stream 2: issue-clock OU / Gaussian fluctuations (Box-Muller)
        if spec.noise_sigma == 0.0:
            noise[b, :] = 0.0
        else:
            prev = 0.0
            for i in range(n_issues + 1):
                n0, n1, n2, n3 = philox4x32_10(i, 0, 0, 2, k0, k1)
                u1 = philox_u01(n0, n1)
                u2 = philox_u01(n2, n3)
                z = math.sqrt(-2.0 * math.log(u1)) * math.cos(two_pi * u2)
                if i == 0:
                    prev = spec.noise_sigma * z
                else:
                    prev = rho * prev + innov_scale * z
                noise[b, i] = prev

        # Stream 3: Poisson thinning marks per shaft (unidirectional enter+paired exit, or
        # independent reversible entry @ bound_rate_s + exit @ exit_bound_rate_s)
        rows: list[tuple[float, float, float, float, float, float, float]] = []
        reversible_exits = spec.exit_bound_rate_s is not None
        if spec.bound_rate_s > 0.0:
            inv_rate = 1.0 / spec.bound_rate_s
            for s in range(spec.n_shafts):
                t_cur = 0.0
                token = 1
                step = 0
                reached_horizon = False
                while step < spec.max_marks_per_shaft:
                    p0, p1, p2, p3 = philox4x32_10(step, s, 0, 3, k0, k1)
                    q0, q1, q2, q3 = philox4x32_10(step, s, 1, 3, k0, k1)
                    dt_arr = -math.log(philox_u01(p0, p1)) * inv_rate
                    t_cur += dt_arr
                    if not (t_cur < horizon):
                        reached_horizon = True
                        break
                    u_draw = philox_u01(p2, p3)
                    dur = -math.log(philox_u01(q0, q1)) * spec.mean_cw_duration_s
                    dur = max(1.0e-4, dur)
                    u_ang = philox_u01(q2, q3)
                    # Deterministic angle + azimuth from counter lane 2
                    w0, w1, _, _ = philox4x32_10(step, s, 2, 3, k0, k1)
                    u_az = philox_u01(w0, w1)
                    ang = spec.mean_turn_angle_rad + spec.turn_angle_spread_rad * (
                        2.0 * u_ang - 1.0
                    )
                    ang = min(math.pi - 1.0e-3, max(0.05, ang))
                    az = two_pi * u_az
                    rows.append((t_cur, float(s), float(token), u_draw, dur, ang, az))
                    if not reversible_exits:
                        t_exit = t_cur + dur
                        if t_exit < horizon:
                            rows.append((t_exit, float(s), float(-token), 0.0, 0.0, 0.0, 0.0))
                    token += 1
                    step += 1
                if not reached_horizon:
                    raise ValueError(
                        f"Philox mark generation overflowed max_marks_per_shaft="
                        f"{spec.max_marks_per_shaft} for batch index {b}, shaft {s} "
                        f"(reached t={t_cur:.6f}s < horizon={horizon:.6f}s)"
                    )
        if reversible_exits:
            assert spec.exit_bound_rate_s is not None
            inv_exit_rate = 1.0 / float(spec.exit_bound_rate_s)
            for s in range(spec.n_shafts):
                t_ex = 0.0
                ex_tok = 1
                step = 0
                reached_exit = False
                while step < spec.max_marks_per_shaft:
                    pe0, pe1, pe2, pe3 = philox4x32_10(step, s, 3, 3, k0, k1)
                    t_ex += -math.log(philox_u01(pe0, pe1)) * inv_exit_rate
                    if not (t_ex < horizon):
                        reached_exit = True
                        break
                    u_ex_draw = philox_u01(pe2, pe3)
                    rows.append((t_ex, float(s), float(-ex_tok), u_ex_draw, 0.0, 0.0, 0.0))
                    ex_tok += 1
                    step += 1
                if not reached_exit:
                    raise ValueError(
                        f"Philox reversible exit mark generation overflowed max_marks_per_shaft="
                        f"{spec.max_marks_per_shaft} for batch index {b}, shaft {s} "
                        f"(reached t={t_ex:.6f}s < horizon={horizon:.6f}s)"
                    )
        total_marks += len(rows)
        if total_marks > 2_147_483_647:
            raise ValueError(
                f"Total generated Philox marks ({total_marks}) exceed int32 indexing limit"
            )
        rows.sort(key=lambda r: (r[0], r[1], r[2]))
        if rows:
            marks_list.append(np.ascontiguousarray(rows, dtype=np.float64))
        else:
            marks_list.append(np.zeros((0, 7), dtype=np.float64))

    return PrecomputedTapes(
        headings,
        marks_list,
        kicks,
        noise,
        bound_rate_s=float(spec.bound_rate_s),
        exit_bound_rate_s=spec.exit_bound_rate_s,
        event_mode="reversible" if spec.exit_bound_rate_s is not None else "baseline",
        n_shafts=int(spec.n_shafts),
        issue_dt_s=float(spec.issue_dt_s),
        n_issues=int(n_issues),
        duration_s=float(horizon),
    )


# ---------------------------------------------------------------------------
# L2-aware batch chunking & multi-GPU shard planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class L2ChunkPlan:
    """L2-cache- and VRAM-aware batch chunking recommendation for fused CUDA runs."""

    total_batch: int
    chunk_size: int
    n_chunks: int
    bytes_per_cell: int
    l2_cache_bytes: int
    estimated_chunk_working_set_bytes: int
    vram_bytes_per_cell: int = 0
    estimated_chunk_vram_bytes: int = 0
    vram_budget_bytes: int | None = None


def plan_l2_batch_chunk(
    n_internal: int,
    n_ports: int,
    n_pools: int,
    n_cycles: int,
    n_reactions: int,
    n_shafts: int,
    batch_size: int,
    *,
    l2_cache_bytes: int = 48 * 1024 * 1024,
    track_extents: bool = False,
    l2_target_fraction: float = 0.85,
    warp_align: int = 256,
    sm_count: int | None = None,
    threads_per_block: int = 64,
    min_sm_waves: int = 4,
    total_global_mem_bytes: int | None = None,
    vram_target_fraction: float = 0.45,
    seconds: float | None = None,
    n_issues: int | None = None,
    n_frames: int | None = None,
    recording_policy: RecordingPolicy | None = None,
    recording_tier: str | None = None,
    record_frames: bool | None = None,
    record_events: bool | None = None,
    record_exposure_frames: bool | None = None,
    record_command_schedules: bool | None = None,
    viz_stride: int | None = None,
    n_viz_channels: int = 0,
    max_switch_events: int = 0,
    accumulate_rotor_phases: bool = False,
    has_imposed: bool = False,
    has_levels: bool = False,
    proposal_bound_rate_s: float = 12.0,
    exit_bound_rate_s: float | None = None,
    marks_per_cell: int | None = None,
    fixed_vram_bytes: int = 0,
    coupled_lut_bytes: int = 0,
    switch_ring_bytes: int = 0,
    n_jump_channels: int = 0,
    n_jump_species: int = 0,
    max_jump_log: int = 0,
    max_thinned_log: int = 0,
    has_stokes_pivot: bool = False,
    has_switch_rings: bool = False,
    has_refresh_queue: bool = False,
    has_direction_tape: bool = False,
    kernel_mode: int = 0,
    is_rk3_simpson: bool = False,
    has_world_params_batch: bool = False,
    n_sample_frames: int = 0,
    sample_bytes_per_frame_per_cell: int = 0,
    bath_tape_len: int = 0,
    record_exch_bath: bool = False,
    n_total_exch: int = 0,
    has_native_direction_tape: bool = False,
) -> L2ChunkPlan:
    """Compute an L2- and VRAM-aware batch chunk size accounting for duration and recording tier.

    Hot working-set bytes determine SM-wave / L2 alignment in thread-per-cell mode
    (``kernel_mode == 0``), while full per-cell VRAM (hot state, final outputs,
    duration-dependent inputs/marks, optional command schedules, forensic frames,
    decimated viz frames, and switch buffers) bounds chunk size against
    ``vram_target_fraction * total_global_mem_bytes`` so long or forensic runs
    split cleanly instead of exhausting GPU memory.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if l2_cache_bytes <= 0 or not (0.1 <= l2_target_fraction <= 1.0):
        raise ValueError("Invalid L2 cache budget")
    if not (0.05 <= vram_target_fraction <= 0.95):
        raise ValueError("Invalid VRAM target fraction")
    if threads_per_block <= 0 or min_sm_waves <= 0:
        raise ValueError("threads_per_block and min_sm_waves must be positive")
    if fixed_vram_bytes < 0:
        raise ValueError("fixed_vram_bytes must be non-negative")
    for _pname, _pval in (
        ("coupled_lut_bytes", coupled_lut_bytes),
        ("switch_ring_bytes", switch_ring_bytes),
        ("n_jump_channels", n_jump_channels),
        ("n_jump_species", n_jump_species),
        ("max_jump_log", max_jump_log),
        ("max_thinned_log", max_thinned_log),
        ("n_sample_frames", n_sample_frames),
        ("sample_bytes_per_frame_per_cell", sample_bytes_per_frame_per_cell),
        ("bath_tape_len", bath_tape_len),
        ("n_total_exch", n_total_exch),
    ):
        if (
            isinstance(_pval, (bool, np.bool_))
            or not isinstance(_pval, (int, np.integer))
            or int(_pval) < 0
        ):
            raise ValueError(f"{_pname} must be a non-negative integer, got {_pval!r}")
    if not (math.isfinite(proposal_bound_rate_s) and proposal_bound_rate_s >= 0.0):
        raise ValueError("proposal_bound_rate_s must be finite and non-negative")
    eff_exit_bound = 0.0 if exit_bound_rate_s is None else float(exit_bound_rate_s)
    if not (math.isfinite(eff_exit_bound) and eff_exit_bound >= 0.0):
        raise ValueError("exit_bound_rate_s must be finite and non-negative")

    # Resolve simulation horizon (issues / 160 Hz frames)
    eff_issues = 0
    eff_frames = 0
    if seconds is not None:
        sec = _check_positive_float(seconds, "seconds")
        eff_issues = int(round(sec / 0.0125))
        if eff_issues <= 0 or abs(sec - eff_issues * 0.0125) > 1.0e-9:
            raise ValueError(f"seconds={seconds!r} must be a positive multiple of 0.0125 s")
        eff_frames = 2 * eff_issues
        if n_issues is not None and int(n_issues) != eff_issues:
            raise ValueError(f"Conflicting seconds={seconds!r} and n_issues={n_issues!r}")
        if n_frames is not None and int(n_frames) != eff_frames:
            raise ValueError(f"Conflicting seconds={seconds!r} and n_frames={n_frames!r}")
    elif n_issues is not None:
        eff_issues = _check_positive_int(int(n_issues), "n_issues")
        eff_frames = (
            2 * eff_issues if n_frames is None else _check_positive_int(int(n_frames), "n_frames")
        )
    elif n_frames is not None:
        eff_frames = _check_positive_int(int(n_frames), "n_frames")
        eff_issues = max(1, eff_frames // 2)

    # Resolve recording tier and per-cell buffer flags
    pol: RecordingPolicy | None = None
    if recording_policy is not None:
        if recording_tier is not None and recording_tier != recording_policy.tier:
            raise ValueError(
                f"Conflicting recording_policy.tier={recording_policy.tier!r} "
                f"and recording_tier={recording_tier!r}"
            )
        pol = recording_policy
    elif recording_tier is not None:
        pol = RecordingPolicy(tier=recording_tier)  # type: ignore[arg-type]

    if pol is not None:
        eff_track = bool(track_extents or pol.checks_enabled)
        eff_rec_frames = (pol.tier == "forensic") if record_frames is None else bool(record_frames)
        eff_rec_events = (pol.tier == "forensic") if record_events is None else bool(record_events)
        eff_rec_exp = (
            (pol.tier == "forensic")
            if record_exposure_frames is None
            else bool(record_exposure_frames)
        )
        eff_rec_cmd = (
            (pol.tier == "forensic")
            if record_command_schedules is None
            else bool(record_command_schedules)
        )
        eff_accum = bool(accumulate_rotor_phases or pol.accumulate_rotor_phases)
        if pol.tier == "viz":
            if viz_stride is not None:
                eff_viz_stride = _check_positive_int(int(viz_stride), "viz_stride")
            elif pol.viz_stride is not None:
                eff_viz_stride = int(pol.viz_stride)
            elif pol.viz_hz is not None:
                eff_viz_stride = max(1, int(round(160.0 / float(pol.viz_hz))))
            else:
                eff_viz_stride = 8
            if n_viz_channels > 0:
                eff_n_viz_ch = int(n_viz_channels)
            elif pol.viz_channels is not None:
                eff_n_viz_ch = len(pol.viz_channels)
            elif isinstance(pol.channel_mask, Mapping):
                eff_n_viz_ch = sum(1 for on in pol.channel_mask.values() if on)
            elif isinstance(pol.channel_mask, int):
                eff_n_viz_ch = int(pol.channel_mask).bit_count()
            else:
                eff_n_viz_ch = len(DEFAULT_VIZ_CHANNELS) + ((n_shafts + 1) if eff_accum else 0)
            if max_switch_events > 0:
                eff_max_sw = int(max_switch_events)
            elif pol.capture_discrete_events and eff_issues > 0:
                eff_max_sw = max(
                    64,
                    int(math.ceil((eff_issues * 0.0125) * n_shafts * proposal_bound_rate_s)),
                )
            else:
                eff_max_sw = 0
        else:
            eff_viz_stride = int(viz_stride or 0)
            eff_n_viz_ch = int(n_viz_channels)
            eff_max_sw = int(max_switch_events)
    else:
        eff_track = bool(track_extents)
        eff_rec_frames = bool(record_frames)
        eff_rec_events = bool(record_events)
        eff_rec_exp = bool(record_exposure_frames)
        eff_rec_cmd = bool(record_command_schedules)
        eff_accum = bool(accumulate_rotor_phases)
        eff_viz_stride = int(viz_stride or 0)
        eff_n_viz_ch = int(n_viz_channels)
        eff_max_sw = int(max_switch_events)

    nv = n_internal + n_ports
    view_count = 51 + 3 * n_shafts
    n_cyc_alloc = max(n_cycles, 1)
    # Hot per-cell SoA state in thread-per-cell mode:
    # x, xc, log_x, inv_x, pred (5*MOL) + d_buf (NV) + delta, dc (2*NS)
    # + ext, ec (2*max(NR,1)) + v, err (2*VIEW) + cmd, prop0 (2*N_SHAFTS) + aux (~288 B)
    hot_doubles_per_cell = (
        4 * n_internal
        + (0 if kernel_mode == 1 else (n_internal + nv))
        + 2 * n_pools
        + 2 * n_cyc_alloc
        + 2 * view_count
        + 2 * n_shafts
    )
    if eff_track:
        hot_doubles_per_cell += 2 * n_reactions
    if eff_accum:
        hot_doubles_per_cell += 2 * (n_shafts + 1)
    jump_soa_bytes = 12 * int(n_jump_channels) + 12 * int(n_jump_species)
    warp_jump_extra_bytes = (
        (8 * int(n_jump_channels) + 4 * int(n_jump_species))
        if (kernel_mode == 1 and n_jump_channels > 0)
        else (4 * int(n_jump_species) if n_jump_species > 0 else 0)
    )
    rk3_scratch_bytes = 0
    if is_rk3_simpson and n_jump_channels > 0:
        if kernel_mode == 0:
            rk3_scratch_bytes += 2 * 8 * nv
        if eff_track:
            rk3_scratch_bytes += 2 * 8 * n_reactions
    warp_cold_bytes = (
        (
            8 * (3 * n_internal + 7 * n_pools + 2 * n_cyc_alloc + 2 * view_count)
            + 2048
            + (768 if has_stokes_pivot else 0)
        )
        if kernel_mode == 1
        else 0
    )
    world_batch_bytes = 80 if has_world_params_batch else 0
    pivot_aux_bytes = 32 if has_stokes_pivot else 0
    switch_aux_bytes = 80 if has_switch_rings else 0
    refresh_queue_bytes = 408 if (has_switch_rings and has_refresh_queue) else 0
    bytes_per_cell = (
        8 * hot_doubles_per_cell
        + 288
        + pivot_aux_bytes
        + switch_aux_bytes
        + (0 if kernel_mode == 1 else (jump_soa_bytes + refresh_queue_bytes + rk3_scratch_bytes))
    )

    # Full per-cell device VRAM estimate (hot state + outputs + duration/tier buffers)
    final_out_doubles = (
        view_count
        + n_pools
        + n_internal
        + n_cyc_alloc
        + (n_reactions if eff_track else 0)
        + 4
        + ((n_shafts + 1) if eff_accum else 0)
    )
    vram_bytes_per_cell = (
        bytes_per_cell
        + (
            (jump_soa_bytes + refresh_queue_bytes + warp_cold_bytes + rk3_scratch_bytes)
            if kernel_mode == 1
            else 0
        )
        + warp_jump_extra_bytes
        + world_batch_bytes
        + 8 * final_out_doubles
        + 64
    )
    if max_jump_log > 0:
        vram_bytes_per_cell += int(max_jump_log) * 2 * 8 + 8
    if max_thinned_log > 0:
        vram_bytes_per_cell += int(max_thinned_log) * 3 * 8 + 8
    if eff_issues > 0:
        eff_sec = eff_issues * 0.0125
        # Kicks [n_issues] + noise [n_issues + 1]
        vram_bytes_per_cell += 8 * (2 * eff_issues + 1)
        if marks_per_cell is not None:
            est_marks = max(0, int(marks_per_cell))
        elif eff_exit_bound > 0.0:
            est_marks = int(
                math.ceil(1.1 * eff_sec * n_shafts * (proposal_bound_rate_s + eff_exit_bound))
            )
        else:
            # Enter + exit marks per shaft at proposal_bound_rate_s with safety headroom
            est_marks = int(math.ceil(2.2 * eff_sec * n_shafts * proposal_bound_rate_s))
        vram_bytes_per_cell += est_marks * 7 * 8
        if has_direction_tape:
            vram_bytes_per_cell += est_marks * 4
        if has_native_direction_tape:
            vram_bytes_per_cell += est_marks * 4 + 4 * n_shafts
        if has_imposed:
            vram_bytes_per_cell += 8 * (eff_issues + 1) * n_shafts
        if has_levels:
            vram_bytes_per_cell += 8 * eff_frames
        if bath_tape_len > 0:
            vram_bytes_per_cell += 8 * int(bath_tape_len)
        if record_exch_bath and n_total_exch > 0:
            vram_bytes_per_cell += 8 * (int(n_total_exch) + 1)
        if n_sample_frames > 0 and sample_bytes_per_frame_per_cell > 0:
            vram_bytes_per_cell += int(n_sample_frames) * int(sample_bytes_per_frame_per_cell)
        if eff_rec_events:
            event_width = 20 + 2 * n_shafts
            vram_bytes_per_cell += est_marks * event_width * 8
        if eff_rec_cmd:
            vram_bytes_per_cell += 2 * 8 * (eff_issues + 1) * n_shafts
        if eff_rec_exp:
            vram_bytes_per_cell += 8 * (eff_frames + 1)
        if eff_rec_frames:
            frame_doubles = (
                view_count
                + n_pools
                + n_internal
                + n_cyc_alloc
                + (n_reactions if eff_track else 0)
            )
            vram_bytes_per_cell += 8 * (eff_frames + 1) * frame_doubles
        if eff_viz_stride > 0 and eff_n_viz_ch > 0:
            n_viz_frames = (eff_frames // eff_viz_stride) + 1
            vram_bytes_per_cell += 8 * n_viz_frames * eff_n_viz_ch
        if eff_max_sw > 0:
            vram_bytes_per_cell += eff_max_sw * 4 * 8 + 4

    budget = int(l2_cache_bytes * l2_target_fraction)
    wave: int | None = None
    if kernel_mode == 1:
        aligned = batch_size
    elif sm_count is not None:
        if sm_count <= 0:
            raise ValueError(f"sm_count must be positive, got {sm_count!r}")
        wave = int(sm_count) * int(threads_per_block)
        l2_waves = max(int(min_sm_waves), budget // max(bytes_per_cell * wave, 1))
        aligned = l2_waves * wave
    else:
        raw_chunk = max(warp_align, budget // max(bytes_per_cell, 1))
        aligned = max(warp_align, (raw_chunk // warp_align) * warp_align)

    eff_fixed_vram_bytes = int(fixed_vram_bytes) + int(coupled_lut_bytes) + int(switch_ring_bytes)
    vram_budget: int | None = None
    if total_global_mem_bytes is not None and total_global_mem_bytes > 0:
        vram_budget = max(1, int(vram_target_fraction * total_global_mem_bytes))
        per_cell_budget = max(1, vram_budget - eff_fixed_vram_bytes)
        max_cells_vram = max(1, per_cell_budget // max(vram_bytes_per_cell, 1))
        if wave is not None and max_cells_vram >= wave:
            vram_aligned = (max_cells_vram // wave) * wave
        elif max_cells_vram >= warp_align:
            vram_aligned = (max_cells_vram // warp_align) * warp_align
        elif max_cells_vram >= threads_per_block:
            vram_aligned = (max_cells_vram // threads_per_block) * threads_per_block
        else:
            vram_aligned = max_cells_vram
        aligned = min(aligned, max(1, vram_aligned))

    chunk_size = min(batch_size, max(1, aligned))
    n_chunks = (batch_size + chunk_size - 1) // chunk_size
    return L2ChunkPlan(
        total_batch=batch_size,
        chunk_size=chunk_size,
        n_chunks=n_chunks,
        bytes_per_cell=bytes_per_cell,
        l2_cache_bytes=l2_cache_bytes,
        estimated_chunk_working_set_bytes=chunk_size * bytes_per_cell,
        vram_bytes_per_cell=vram_bytes_per_cell,
        estimated_chunk_vram_bytes=chunk_size * vram_bytes_per_cell + eff_fixed_vram_bytes,
        vram_budget_bytes=vram_budget,
    )


@dataclass(frozen=True)
class DeviceShard:
    """One contiguous batch slice assigned to a specific CUDA device."""

    device_id: int
    start: int
    stop: int

    @property
    def count(self) -> int:
        return self.stop - self.start


def plan_device_shards(
    batch_size: int,
    device_ids: Sequence[int],
    *,
    min_per_shard: int = 2,
) -> tuple[DeviceShard, ...]:
    """Partition ``batch_size`` trajectories deterministically across CUDA devices."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    devs = tuple(int(d) for d in device_ids)
    if not devs:
        raise ValueError("device_ids must be non-empty")
    if any(d < 0 for d in devs):
        raise ValueError(f"CUDA device IDs must be non-negative, got {devs}")
    if len(devs) == 1 or batch_size < max(1, min_per_shard) * len(devs):
        return (DeviceShard(device_id=devs[0], start=0, stop=batch_size),)
    base, rem = divmod(batch_size, len(devs))
    shards: list[DeviceShard] = []
    cur = 0
    for idx, dev in enumerate(devs):
        sz = base + (1 if idx < rem else 0)
        if sz > 0:
            shards.append(DeviceShard(device_id=dev, start=cur, stop=cur + sz))
            cur += sz
    return tuple(shards)


# ---------------------------------------------------------------------------
# Verification, audit reports, and flat declarative FusedGraphIR
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GraphVerificationReport:
    """Static conservation, neutrality, and topology verification summary."""

    ok: bool
    n_species_internal: int
    n_ports: int
    n_pools: int
    n_reactions: int
    n_active_cycles: int
    max_reactant_molecularity: int
    max_product_molecularity: int
    max_charge_imbalance: float
    max_inventory_imbalance: float
    non_site_touches_site_hypercube: bool
    thermodynamically_neutral_modifiers: bool
    errors: tuple[str, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True)
class AuditSummary:
    """Vectorized independent CPU conservation and world free-energy audit result."""

    n_cells: int
    audit_ms: float
    max_world_pJ: float
    max_inventory_uM: float
    max_stoich_uM: float | None
    max_voltage_mV: float
    min_energy_ratio: float
    min_biochemical_uM: float
    passed: bool
    mode: str = "quick"
    max_pools_mM: float | None = None
    max_cell_work_pJ: float | None = None
    max_network_work_pJ: float | None = None
    unmeasured_checks: tuple[str, ...] = ()
    max_mechanical_work_pJ: float | None = None
    max_switch_work_pJ: float | None = None
    max_jump_copy_err: int | None = None


def _compute_ir_sha256(
    name: str,
    species: tuple[SpeciesSpec, ...],
    pools: tuple[SpeciesSpec, ...],
    reactions: tuple[ReactionSpec, ...],
    cycles: tuple[ActiveCycleSpec, ...],
    pool_roles: PoolRoleBindings,
    signal_roles: SignalRoleBindings,
    capacitor: BufferCapacitorParams,
    motor: MotorMechanicsParams,
    signaling: SignalingArrayParams,
    arrays: Sequence[np.ndarray],
    *,
    coupled_activity_lut: CoupledActivityLutSpec | None = None,
    stokes_pivot: StokesPivotSpec | None = None,
    discrete_jumps: DiscreteJumpSpec | None = None,
    switch_rings: SwitchRingSpec | None = None,
) -> str:
    h = hashlib.sha256()
    meta: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "name": name,
        "species": [asdict(s) for s in species],
        "pools": [asdict(p) for p in pools],
        "reactions": [asdict(r) for r in reactions],
        "cycles": [asdict(c) for c in cycles],
        "pool_roles": asdict(pool_roles),
        "signal_roles": asdict(signal_roles),
        "capacitor": asdict(capacitor),
        "motor_scalars": {
            k: v
            for k, v in asdict(motor).items()
            if not isinstance(v, np.ndarray)
        },
        "signaling_scalars": {
            k: v
            for k, v in asdict(signaling).items()
            if not isinstance(v, np.ndarray)
        },
    }
    if coupled_activity_lut is not None:
        lut = coupled_activity_lut
        # Hash all LUT scalars/metadata + canonical coeffs_sha256 (never raw huge float JSON lists)
        meta["coupled_activity_lut"] = {
            "bins": int(lut.bins),
            "degree": int(lut.degree),
            "domain_min": float(lut.domain_min),
            "bin_step": float(lut.bin_step),
            "coord_offset": float(lut.coord_offset),
            "coord_scale": float(lut.coord_scale),
            "coeffs_shape": (
                None if lut.coeffs is None else [int(d) for d in lut.coeffs.shape]
            ),
            "coeffs_sha256": str(lut.coeffs_sha256).lower(),
            "fallback_mode": int(lut.fallback_mode),
            "patch_size": int(lut.patch_size),
            "correlation_rho": float(lut.correlation_rho),
            "class_weights_sha256": (
                None if lut.class_weights is None else array_sha256(lut.class_weights)
            ),
            "patch_coupling_sha256": (
                None if lut.patch_coupling is None else array_sha256(lut.patch_coupling)
            ),
        }
    if stokes_pivot is not None:
        sp = stokes_pivot
        meta["stokes_pivot"] = {
            "resistance_matrix_sha256": array_sha256(sp.resistance_matrix),
            "body_velocity_map_sha256": array_sha256(sp.body_velocity_map),
            "pivot_link_sha256": array_sha256(sp.pivot_link),
            "pivot_ratio_sha256": array_sha256(sp.pivot_ratio),
            "shaft_axes_sha256": array_sha256(sp.shaft_axes),
            "pivot_drag_sha256": array_sha256(sp.pivot_drag),
            "viscoelastic_tau_s": float(sp.viscoelastic_tau_s),
            "viscoelastic_stiffness": float(sp.viscoelastic_stiffness),
            "max_newton_iters": int(sp.max_newton_iters),
            "newton_tol": float(sp.newton_tol),
            "residual_tol": float(sp.residual_tol),
            "force_torque_tol": float(sp.force_torque_tol),
            "min_heat_tol": float(sp.min_heat_tol),
            "use_exact_helical_integral": bool(sp.use_exact_helical_integral),
        }
        if sp.coupling_mode != "direct":
            meta["stokes_pivot"]["coupling_mode"] = str(sp.coupling_mode)
        if sp.body_roll_ratio is not None:
            meta["stokes_pivot"]["body_roll_ratio_sha256"] = array_sha256(sp.body_roll_ratio)
    if discrete_jumps is not None:
        dj = discrete_jumps
        meta["discrete_jumps"] = {
            "molecule_quantum_uM": float(dj.molecule_quantum_uM),
            "species_indices_sha256": array_sha256(dj.species_indices),
            "initial_copies_sha256": array_sha256(dj.initial_copies),
            "src_species_sha256": array_sha256(dj.src_species),
            "dst_species_sha256": array_sha256(dj.dst_species),
            "cofactor_in_sha256": array_sha256(dj.cofactor_in),
            "cofactor_out_sha256": array_sha256(dj.cofactor_out),
            "parent_rxn_id_sha256": array_sha256(dj.parent_rxn_id),
            "parent_rxn_sign_sha256": array_sha256(dj.parent_rxn_sign),
            "team_class_sha256": array_sha256(dj.team_class),
            "direction_sha256": array_sha256(dj.direction),
            "is_reverse_sha256": array_sha256(dj.is_reverse),
            "rate_const_sha256": array_sha256(dj.rate_const),
            "n_activity_groups": int(dj.n_activity_groups),
            "channel_group_sha256": array_sha256(dj.channel_group),
            "group_team_class_sha256": array_sha256(dj.group_team_class),
            "group_shift_delta_sha256": array_sha256(dj.group_shift_delta),
            "prng_channel_offset": int(dj.prng_channel_offset),
            "prng_seed_salt": int(dj.prng_seed_salt),
            "max_midpoint_iters": int(dj.max_midpoint_iters),
            "midpoint_tol_s": float(dj.midpoint_tol_s),
            "hazard_overshoot_tol": float(dj.hazard_overshoot_tol),
            "replaces_continuous_site_pairs": bool(dj.replaces_continuous_site_pairs),
        }
        if dj.remainder_mode != "frozen":
            meta["discrete_jumps"]["remainder_mode"] = str(dj.remainder_mode)
        if dj.chemistry_integrator != "midpoint":
            meta["discrete_jumps"]["chemistry_integrator"] = str(dj.chemistry_integrator)
        if dj.omitted_site_pair_rxn_ids:
            meta["discrete_jumps"]["omitted_site_pair_rxn_ids"] = [
                int(x) for x in dj.omitted_site_pair_rxn_ids
            ]
        if dj.ring_binding_jumps is not None:
            rbj = dj.ring_binding_jumps
            rbj_meta: dict[str, Any] = {
                "free_subunit_idx": int(rbj.free_subunit_idx),
                "local_ligand_indices_sha256": array_sha256(rbj.local_ligand_indices),
                "free_ligand_idx": int(rbj.free_ligand_idx),
                "water_port_idx": int(rbj.water_port_idx),
                "pi_port_idx": int(rbj.pi_port_idx),
                "proton_port_idx": int(rbj.proton_port_idx),
            }
            if rbj.prng_channel_offset is not None:
                rbj_meta["prng_channel_offset"] = int(rbj.prng_channel_offset)
            meta["discrete_jumps"]["ring_binding_jumps"] = rbj_meta
    if switch_rings is not None:
        sw = switch_rings
        # Hash all scalars + tables_sha256 (never raw table float lists in JSON!)
        meta["switch_rings"] = {
            "n_shafts": int(sw.n_shafts),
            "max_ring_sites": int(sw.max_ring_sites),
            "refresh_streams_per_shaft": int(sw.refresh_streams_per_shaft),
            "refresh_rates_s_sha256": array_sha256(sw.refresh_rates_s),
            "tables_sha256": str(sw.tables_sha256).lower(),
            "entry_bound_rate_s": float(sw.entry_bound_rate_s),
            "exit_bound_rate_s": float(sw.exit_bound_rate_s),
            "thinned_channel_mask_sha256": (
                None if sw.thinned_channel_mask is None else array_sha256(sw.thinned_channel_mask)
            ),
            "local_support_limit": float(sw.local_support_limit),
            "reverse_support_limit": float(sw.reverse_support_limit),
            "refresh_prng_channel_base": int(sw.refresh_prng_channel_base),
            "initial_ring_states": [int(s) for s in sw.initial_ring_states],
        }
        if sw.ring_occupancy_mode != "bound_species":
            meta["switch_rings"]["ring_occupancy_mode"] = str(sw.ring_occupancy_mode)
        if sw.refresh_transition_mode != "audit_only":
            meta["switch_rings"]["refresh_transition_mode"] = str(sw.refresh_transition_mode)
        if not sw.refresh_couple_direction_log:
            meta["switch_rings"]["refresh_couple_direction_log"] = False
        if sw.refresh_step_deltas is not None:
            meta["switch_rings"]["refresh_step_deltas"] = [int(v) for v in sw.refresh_step_deltas]
        if sw.allow_zero_ring_species:
            meta["switch_rings"]["allow_zero_ring_species"] = True
        if sw.continuous_ring_exchange_disabled:
            meta["switch_rings"]["continuous_ring_exchange_disabled"] = True
        if sw.switch_table_mode != "direction":
            meta["switch_rings"]["switch_table_mode"] = str(sw.switch_table_mode)
    h.update(json.dumps(meta, sort_keys=True).encode("utf-8"))
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        h.update(str(a.shape).encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(a.view(np.uint8).tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class FusedGraphIR:
    """Flat, immutable, JSON-serializable declarative chemical-mechanical graph IR."""

    schema: str
    name: str
    sha256: str
    # Declarative specifications
    species: tuple[SpeciesSpec, ...]     # n_internal + n_ports
    pools: tuple[SpeciesSpec, ...]       # n_pools
    reactions: tuple[ReactionSpec, ...]  # n_reactions
    cycles: tuple[ActiveCycleSpec, ...]  # n_cycles
    pool_roles: PoolRoleBindings
    signal_roles: SignalRoleBindings
    capacitor: BufferCapacitorParams
    motor: MotorMechanicsParams
    signaling: SignalingArrayParams
    # Lowered numerical arrays (contiguous float64 / int32)
    model_initial: np.ndarray            # [n_pools]
    outside: np.ndarray                  # [n_pools]
    free_kinetic0: np.ndarray            # [n_pools]
    mu_out: np.ndarray                   # [n_pools]
    gibbs_ref: np.ndarray                # [n_pools + 1]
    gibbs_mu: np.ndarray                 # [n_pools + 1]
    pool_valence: np.ndarray             # [n_pools]
    inside_nu: np.ndarray                # [n_cycles, n_pools]
    outside_nu: np.ndarray               # [n_cycles, n_pools]
    drive0: np.ndarray                   # [n_cycles]
    charge_nu: np.ndarray                # [n_cycles]
    capacity: np.ndarray                 # [n_cycles]
    share: np.ndarray                    # [n_cycles]
    km: np.ndarray                       # [n_cycles, nk]
    sat_index: np.ndarray                # [n_cycles, nk] int32
    outside_activity: np.ndarray         # [n_cycles]
    body_mu: np.ndarray                  # [n_pools] = mu0_pool - log(c0)
    signal0: np.ndarray                  # [n_internal]
    start_delta: np.ndarray              # [n_pools]
    signal_mu: np.ndarray                # [n_internal + n_ports]
    signal_z: np.ndarray                 # [n_internal]
    port_map: np.ndarray                 # [n_ports] int32
    port_external: np.ndarray            # [n_ports] int32
    inventory_matrix: np.ndarray | None = None  # [n_inv, n_internal] moiety conservation rows
    # Optional statically-gated extension hooks (default None => 0-ULP baseline invariance)
    coupled_activity_lut: CoupledActivityLutSpec | None = None
    stokes_pivot: StokesPivotSpec | None = None
    discrete_jumps: DiscreteJumpSpec | None = None
    switch_rings: SwitchRingSpec | None = None

    @property
    def n_internal(self) -> int:
        return int(self.signal0.shape[0])

    @property
    def n_ports(self) -> int:
        return int(self.port_map.shape[0])

    @property
    def n_species_total(self) -> int:
        return self.n_internal + self.n_ports

    @property
    def n_pools(self) -> int:
        return int(self.model_initial.shape[0])

    @property
    def n_cycles(self) -> int:
        return int(self.capacity.shape[0])

    @property
    def nk(self) -> int:
        return int(self.km.shape[1]) if self.km.ndim == 2 else 0

    @property
    def n_reactions(self) -> int:
        return len(self.reactions)

    @property
    def n_pairs(self) -> int:
        return (self.signal_roles.write_end - self.signal_roles.write_first) // 2

    @property
    def n_classes(self) -> int:
        return len(self.signaling.class_site_counts)

    @property
    def total_sites(self) -> int:
        return int(sum(self.signaling.class_site_counts))

    @property
    def n_shafts(self) -> int:
        return int(self.motor.n_shafts)

    @property
    def port_rxn_ids(self) -> np.ndarray:
        """Reaction indices touching at least one boundary port."""
        ids = [
            r.id
            for r in self.reactions
            if any(idx >= self.n_internal for idx in (*r.reactants, *r.products))
        ]
        return np.asarray(ids, dtype=np.int32)

    def stoichiometry_internal(self) -> np.ndarray:
        """Dense ``[n_internal, n_reactions]`` stoichiometric matrix."""
        mat = np.zeros((self.n_internal, self.n_reactions), dtype=np.float64)
        for r in self.reactions:
            for idx in r.reactants:
                if 0 <= idx < self.n_internal:
                    mat[idx, r.id] -= 1.0
            for idx in r.products:
                if 0 <= idx < self.n_internal:
                    mat[idx, r.id] += 1.0
        return mat

    def stoichiometry_ports(self) -> np.ndarray:
        """Dense ``[n_ports, n_reactions]`` stoichiometric matrix for boundary ports."""
        mat = np.zeros((self.n_ports, self.n_reactions), dtype=np.float64)
        for r in self.reactions:
            for idx in r.reactants:
                if self.n_internal <= idx < self.n_species_total:
                    mat[idx - self.n_internal, r.id] -= 1.0
            for idx in r.products:
                if self.n_internal <= idx < self.n_species_total:
                    mat[idx - self.n_internal, r.id] += 1.0
        return mat

    @classmethod
    def create(
        cls,
        *,
        name: str,
        species: Sequence[SpeciesSpec],
        pools: Sequence[SpeciesSpec],
        reactions: Sequence[ReactionSpec],
        cycles: Sequence[ActiveCycleSpec],
        pool_roles: PoolRoleBindings,
        signal_roles: SignalRoleBindings,
        capacitor: BufferCapacitorParams,
        motor: MotorMechanicsParams,
        signaling: SignalingArrayParams,
        model_initial: np.ndarray,
        outside: np.ndarray,
        free_kinetic0: np.ndarray,
        mu_out: np.ndarray,
        gibbs_ref: np.ndarray,
        gibbs_mu: np.ndarray,
        pool_valence: np.ndarray,
        inside_nu: np.ndarray,
        outside_nu: np.ndarray,
        drive0: np.ndarray,
        charge_nu: np.ndarray,
        capacity: np.ndarray,
        share: np.ndarray,
        km: np.ndarray,
        sat_index: np.ndarray,
        outside_activity: np.ndarray,
        body_mu: np.ndarray,
        signal0: np.ndarray,
        start_delta: np.ndarray,
        signal_mu: np.ndarray,
        signal_z: np.ndarray,
        port_map: np.ndarray,
        port_external: np.ndarray,
        inventory_matrix: np.ndarray | None = None,
        coupled_activity_lut: CoupledActivityLutSpec | None = None,
        stokes_pivot: StokesPivotSpec | None = None,
        discrete_jumps: DiscreteJumpSpec | None = None,
        switch_rings: SwitchRingSpec | None = None,
    ) -> FusedGraphIR:
        """Construct an immutable ``FusedGraphIR`` with contiguous arrays and SHA-256."""
        sp_t = tuple(species)
        pl_t = tuple(pools)
        rx_t = tuple(reactions)
        cy_t = tuple(cycles)

        def f64(x: Any) -> np.ndarray:
            return np.ascontiguousarray(x, dtype=np.float64)

        def i32(x: Any) -> np.ndarray:
            return np.ascontiguousarray(x, dtype=np.int32)

        motor_c = replace(
            motor,
            motor_body=f64(motor.motor_body),
            motor_gears=f64(motor.motor_gears),
            grouped_resistance=f64(motor.grouped_resistance),
            hydro_coupling=f64(motor.hydro_coupling),
            fluid_coeffs=f64(motor.fluid_coeffs),
        )
        sig_c = replace(
            signaling,
            setpoint=f64(signaling.setpoint),
            abundance=f64(signaling.abundance),
            mixture=f64(signaling.mixture),
            chain_totals=f64(signaling.chain_totals),
            mark_weight=f64(signaling.mark_weight),
            mark_class=i32(signaling.mark_class),
            site_access=f64(signaling.site_access),
            writing_class=i32(signaling.writing_class),
            demand=f64(signaling.demand),
            budget=f64(signaling.budget),
            half_sat=f64(signaling.half_sat),
            renewal_k=f64(signaling.renewal_k),
            renewal_ref=f64(signaling.renewal_ref),
        )

        arrs = (
            f64(model_initial),
            f64(outside),
            f64(free_kinetic0),
            f64(mu_out),
            f64(gibbs_ref),
            f64(gibbs_mu),
            f64(pool_valence),
            f64(inside_nu),
            f64(outside_nu),
            f64(drive0),
            f64(charge_nu),
            f64(capacity),
            f64(share),
            f64(km),
            i32(sat_index),
            f64(outside_activity),
            f64(body_mu),
            f64(signal0),
            f64(start_delta),
            f64(signal_mu),
            f64(signal_z),
            i32(port_map),
            i32(port_external),
        )
        inv_arr = None if inventory_matrix is None else f64(inventory_matrix)
        hash_arrays = (
            *arrs,
            motor_c.motor_body,
            motor_c.motor_gears,
            motor_c.grouped_resistance,
            motor_c.hydro_coupling,
            motor_c.fluid_coeffs,
            sig_c.setpoint,
            sig_c.abundance,
            sig_c.mixture,
            sig_c.chain_totals,
            sig_c.mark_weight,
            sig_c.mark_class,
            sig_c.site_access,
            sig_c.writing_class,
            sig_c.demand,
            sig_c.budget,
            sig_c.half_sat,
            sig_c.renewal_k,
            sig_c.renewal_ref,
            *([] if inv_arr is None else [inv_arr]),
        )
        digest = _compute_ir_sha256(
            name,
            sp_t,
            pl_t,
            rx_t,
            cy_t,
            pool_roles,
            signal_roles,
            capacitor,
            motor_c,
            sig_c,
            hash_arrays,
            coupled_activity_lut=coupled_activity_lut,
            stokes_pivot=stokes_pivot,
            discrete_jumps=discrete_jumps,
            switch_rings=switch_rings,
        )
        return cls(
            schema=SCHEMA_VERSION,
            name=name,
            sha256=digest,
            species=sp_t,
            pools=pl_t,
            reactions=rx_t,
            cycles=cy_t,
            pool_roles=pool_roles,
            signal_roles=signal_roles,
            capacitor=capacitor,
            motor=motor_c,
            signaling=sig_c,
            model_initial=arrs[0],
            outside=arrs[1],
            free_kinetic0=arrs[2],
            mu_out=arrs[3],
            gibbs_ref=arrs[4],
            gibbs_mu=arrs[5],
            pool_valence=arrs[6],
            inside_nu=arrs[7],
            outside_nu=arrs[8],
            drive0=arrs[9],
            charge_nu=arrs[10],
            capacity=arrs[11],
            share=arrs[12],
            km=arrs[13],
            sat_index=arrs[14],
            outside_activity=arrs[15],
            body_mu=arrs[16],
            signal0=arrs[17],
            start_delta=arrs[18],
            signal_mu=arrs[19],
            signal_z=arrs[20],
            port_map=arrs[21],
            port_external=arrs[22],
            inventory_matrix=inv_arr,
            coupled_activity_lut=coupled_activity_lut,
            stokes_pivot=stokes_pivot,
            discrete_jumps=discrete_jumps,
            switch_rings=switch_rings,
        )

    def verify(self) -> GraphVerificationReport:
        """Statically verify finiteness, bounds, charge balance, inventories, and consistency."""
        errors: list[str] = []
        notes: list[str] = []

        def _check_finite_arr(arr: np.ndarray | None, label: str) -> None:
            if arr is not None and arr.size > 0 and not np.all(np.isfinite(arr)):
                errors.append(f"Non-finite (NaN/inf) values in {label}")

        def _check_finite_dc(obj: Any, label: str) -> None:
            for f in fields(obj):
                val = getattr(obj, f.name)
                if isinstance(val, np.ndarray):
                    _check_finite_arr(val, f"{label}.{f.name}")
                elif isinstance(val, float) and not math.isfinite(val):
                    errors.append(f"Non-finite scalar {label}.{f.name}={val!r}")

        for arr_name in (
            "model_initial", "outside", "free_kinetic0", "mu_out", "gibbs_ref", "gibbs_mu",
            "pool_valence", "inside_nu", "outside_nu", "drive0", "charge_nu", "capacity",
            "share", "km", "outside_activity", "body_mu", "signal0", "start_delta",
            "signal_mu", "signal_z", "inventory_matrix",
        ):
            _check_finite_arr(getattr(self, arr_name), arr_name)
        _check_finite_dc(self.capacitor, "capacitor")
        _check_finite_dc(self.motor, "motor")
        _check_finite_dc(self.signaling, "signaling")
        _check_finite_dc(self.pool_roles, "pool_roles")

        for sc_name, sc_val in (
            ("capacitor.thermal", self.capacitor.thermal),
            ("capacitor.ions", self.capacitor.ions),
            ("capacitor.kd", self.capacitor.kd),
            ("capacitor.gibbs_scale", self.capacitor.gibbs_scale),
            ("capacitor.capacitance", self.capacitor.capacitance),
            ("motor.unit_to_uM", self.motor.unit_to_uM),
            ("motor.base_entry", self.motor.base_entry),
            ("motor.bias", self.motor.bias),
            ("motor.prop_fraction0", self.motor.prop_fraction0),
            ("motor.prop_limit", self.motor.prop_limit),
        ):
            if not (math.isfinite(sc_val) and sc_val > 0.0):
                errors.append(f"Scalar {sc_name} must be finite and positive, got {sc_val!r}")

        if self.n_internal <= 0 or self.n_pools <= 0:
            errors.append("IR must declare at least one internal species and one bulk pool")
        if len(self.species) != self.n_species_total:
            errors.append(
                f"species length {len(self.species)} != n_internal + n_ports "
                f"({self.n_species_total})"
            )
        if len(self.pools) != self.n_pools:
            errors.append(f"pools length {len(self.pools)} != n_pools ({self.n_pools})")
        if len(self.cycles) != self.n_cycles:
            errors.append(f"cycles length {len(self.cycles)} != n_cycles ({self.n_cycles})")
        if not np.all(np.isfinite(self.signal0)) or not np.all(self.signal0 > 0.0):
            errors.append("Non-positive or non-finite internal species initial concentration")
        if (
            not np.all(np.isfinite(self.model_initial))
            or not np.all(self.model_initial > 0.0)
            or not np.all(np.isfinite(self.free_kinetic0))
            or not np.all(self.free_kinetic0 > 0.0)
        ):
            errors.append("Non-positive or non-finite pool initial or free kinetic concentration")
        if self.n_shafts != 5:
            errors.append(
                f"Fused rotary hydrodynamics currently requires n_shafts == 5, got {self.n_shafts}"
            )
        if self.n_classes < 1:
            errors.append(f"n_classes must be >= 1, got {self.n_classes}")
        else:
            sig = self.signaling
            if len(sig.class_names) != self.n_classes:
                errors.append(
                    f"signaling.class_names length {len(sig.class_names)} != "
                    f"n_classes ({self.n_classes})"
                )
            if any(int(c) < 0 for c in sig.class_site_counts):
                errors.append(
                    "signaling.class_site_counts contains negative entries: "
                    f"{sig.class_site_counts!r}"
                )
            if sig.mark_class.shape != (self.total_sites,):
                errors.append(
                    f"signaling.mark_class shape {sig.mark_class.shape} != ({self.total_sites},)"
                )
            if sig.mark_weight.shape != (self.total_sites,):
                errors.append(
                    f"signaling.mark_weight shape {sig.mark_weight.shape} != ({self.total_sites},)"
                )
            if sig.demand.shape != (4, self.total_sites):
                errors.append(
                    f"signaling.demand shape {sig.demand.shape} != (4, {self.total_sites})"
                )
            if sig.mixture.shape != (self.n_classes, self.n_classes):
                errors.append(
                    f"signaling.mixture shape {sig.mixture.shape} != "
                    f"({self.n_classes}, {self.n_classes})"
                )
            for sname, sarr, expected_shape in (
                ("setpoint", sig.setpoint, (self.n_classes,)),
                ("abundance", sig.abundance, (self.n_classes,)),
                ("chain_totals", sig.chain_totals, (self.n_classes,)),
                ("budget", sig.budget, (self.n_classes, 2)),
                ("half_sat", sig.half_sat, (self.n_classes, 2)),
            ):
                if sarr.shape != expected_shape:
                    errors.append(
                        f"signaling.{sname} shape {sarr.shape} != expected {expected_shape}"
                    )

        # Pool role bounds and outside positivity
        pr = self.pool_roles
        for pname in (
            "proton_pool", "buffer_pool", "field_pool", "redox_ox_pool",
            "redox_red_pool", "energy_high_pool", "energy_low_pool", "oxygen_pool",
        ):
            pidx = int(getattr(pr, pname))
            if not (0 <= pidx < self.n_pools):
                errors.append(f"pool_roles.{pname}={pidx} out of range [0, {self.n_pools})")
        if np.any(self.outside < 0.0):
            errors.append("Negative concentration in outside pool array")
        if 0 <= pr.field_pool < self.n_pools and not (
            math.isfinite(float(self.outside[pr.field_pool]))
            and float(self.outside[pr.field_pool]) > 0.0
        ):
            errors.append(
                f"outside[field_pool] must be finite and positive, "
                f"got {self.outside[pr.field_pool]!r}"
            )
        if 0 <= pr.proton_pool < self.n_pools and not (
            math.isfinite(float(self.outside[pr.proton_pool]))
            and float(self.outside[pr.proton_pool]) > 0.0
        ):
            errors.append(
                f"outside[proton_pool] must be finite and positive, "
                f"got {self.outside[pr.proton_pool]!r}"
            )
        for j in range(self.n_ports):
            pm = int(self.port_map[j])
            if not (0 <= pm < self.n_pools):
                errors.append(f"port_map[{j}]={pm} out of range [0, {self.n_pools})")
            elif int(self.port_external[j]) != 0 and not (float(self.outside[pm]) > 0.0):
                errors.append(
                    f"External port {j} maps to pool {pm} with non-positive "
                    f"outside={self.outside[pm]!r}"
                )

        # Signal role bounds & [write_first, write_end) validity
        sr = self.signal_roles
        if not (0 <= sr.write_first <= sr.write_end <= self.n_reactions):
            errors.append(
                f"Invalid write range [{sr.write_first}, {sr.write_end}) for "
                f"n_reactions={self.n_reactions}"
            )
        elif (sr.write_end - sr.write_first) % 2 != 0:
            errors.append("write_end - write_first must be even (write/erase pairs)")

        if sr.ring_first >= 0 and sr.ring_first + 3 * self.n_shafts > self.n_internal:
            errors.append(
                f"ring_first={sr.ring_first} overflows n_internal={self.n_internal} "
                f"for n_shafts={self.n_shafts}"
            )
        for idx_name in (
            "redox_ox_idx", "redox_red_idx", "proton_bound_idx", "proton_free_idx",
            "carrier_primary_idx", "carrier_fallback_idx", "ligand_bound_idx",
            "erase_enzyme_idx", "binding_regulator_idx",
        ):
            iv = int(getattr(sr, idx_name))
            if iv != -1 and not (0 <= iv < self.n_internal):
                errors.append(
                    f"signal_roles.{idx_name}={iv} out of range [0, {self.n_internal})"
                )
        for idx_name in (
            "proton_port_idx", "energy_port_idx", "reductant_port_idx",
            "carbon_port_idx", "field_port_idx",
        ):
            iv = int(getattr(sr, idx_name))
            if iv != -1 and not (self.n_internal <= iv < self.n_species_total):
                errors.append(
                    f"signal_roles.{idx_name}={iv} out of port range "
                    f"[{self.n_internal}, {self.n_species_total})"
                )

        # Declarative species/pools vs lowered arrays consistency
        if len(self.species) == self.n_species_total:
            for i, sp in enumerate(self.species):
                if sp.id != i:
                    errors.append(f"species[{i}] ({sp.name}) has non-contiguous id={sp.id}")
                if not (
                    math.isfinite(sp.valence)
                    and math.isfinite(sp.mu0)
                    and math.isfinite(sp.initial)
                ):
                    errors.append(f"species[{i}] ({sp.name}) has non-finite scalar field")
                if not math.isclose(sp.mu0, float(self.signal_mu[i]), rel_tol=0.0, abs_tol=1e-12):
                    errors.append(
                        f"species[{i}].mu0={sp.mu0} disagrees with lowered signal_mu[{i}]="
                        f"{self.signal_mu[i]}"
                    )
                if i < self.n_internal:
                    if not math.isclose(
                        sp.valence, float(self.signal_z[i]), rel_tol=0.0, abs_tol=1e-12
                    ):
                        errors.append(
                            f"species[{i}].valence={sp.valence} disagrees with lowered "
                            f"signal_z[{i}]={self.signal_z[i]}"
                        )
                    if not math.isclose(
                        sp.initial, float(self.signal0[i]), rel_tol=0.0, abs_tol=1e-12
                    ):
                        errors.append(
                            f"species[{i}].initial={sp.initial} disagrees with lowered "
                            f"signal0[{i}]={self.signal0[i]}"
                        )
        if len(self.pools) == self.n_pools:
            for i, pl in enumerate(self.pools):
                if pl.id != i:
                    errors.append(f"pools[{i}] ({pl.name}) has non-contiguous id={pl.id}")
                if not (
                    math.isfinite(pl.valence)
                    and math.isfinite(pl.mu0)
                    and math.isfinite(pl.initial)
                ):
                    errors.append(f"pools[{i}] ({pl.name}) has non-finite scalar field")
                if not math.isclose(
                    pl.valence, float(self.pool_valence[i]), rel_tol=0.0, abs_tol=1e-12
                ):
                    errors.append(
                        f"pools[{i}].valence={pl.valence} disagrees with pool_valence[{i}]="
                        f"{self.pool_valence[i]}"
                    )
                if not math.isclose(
                    pl.initial, float(self.model_initial[i]), rel_tol=0.0, abs_tol=1e-12
                ):
                    errors.append(
                        f"pools[{i}].initial={pl.initial} disagrees with model_initial[{i}]="
                        f"{self.model_initial[i]}"
                    )

        valences = np.array([s.valence for s in self.species], dtype=np.float64)
        max_q_err = 0.0
        max_lhs = 0
        max_rhs = 0
        non_site_hits_sites = False
        all_neutral = True

        sf = sr.site_first
        site_lo = sf if sf >= 0 else -1
        site_hi = (sf + self.total_sites) if sf >= 0 else -1
        n_gates = 4 + 2 * self.n_shafts
        write_range_valid = (
            0 <= sr.write_first <= sr.write_end <= self.n_reactions
            and (sr.write_end - sr.write_first) % 2 == 0
        )

        # Validate power-binding and precursor-renewal feature bindings
        if self.signaling.power_binding_enabled:
            bexp = self.signaling.binding_exponent
            if isinstance(bexp, bool) or bexp not in (1, 2):
                errors.append(
                    f"signaling.binding_exponent must be 1 or 2 when power_binding_enabled=True, "
                    f"got {bexp!r}"
                )
            if not (0 <= sr.binding_regulator_idx < self.n_internal):
                errors.append(
                    "power_binding_enabled=True requires "
                    f"0 <= signal_roles.binding_regulator_idx < {self.n_internal}, "
                    f"got {sr.binding_regulator_idx}"
                )
            if not (math.isfinite(self.signaling.binding_ref) and self.signaling.binding_ref > 0.0):
                errors.append(
                    "power_binding_enabled=True requires positive finite signaling.binding_ref, "
                    f"got {self.signaling.binding_ref!r}"
                )
        if self.signaling.renewal_enabled:
            for pnm in ("energy_port_idx", "reductant_port_idx", "carbon_port_idx"):
                pidx = int(getattr(sr, pnm))
                if not (self.n_internal <= pidx < self.n_species_total):
                    errors.append(
                        f"renewal_enabled=True requires signal_roles.{pnm} in port range "
                        f"[{self.n_internal}, {self.n_species_total}), got {pidx}"
                    )

        rxn_ids_valid = True
        rxn_species_valid = True
        for rxn_pos, r in enumerate(self.reactions):
            if r.id != rxn_pos:
                rxn_ids_valid = False
                errors.append(f"reactions[{rxn_pos}] ({r.name}) has non-contiguous id={r.id}")
            max_lhs = max(max_lhs, len(r.reactants))
            max_rhs = max(max_rhs, len(r.products))
            if r.modifier.kind not in VALID_MODIFIER_KINDS:
                errors.append(f"rxn {r.id} ({r.name}): unknown modifier kind {r.modifier.kind!r}")
                all_neutral = False
            if not (0 <= r.modifier.gate_id < n_gates):
                errors.append(
                    f"rxn {r.id} ({r.name}): modifier.gate_id={r.modifier.gate_id} "
                    f"out of range [0, {n_gates})"
                )
            if r.modifier.kind == "rotor_direction_gate":
                if not (0 <= r.modifier.shaft < self.n_shafts):
                    errors.append(
                        f"rxn {r.id} ({r.name}): rotor_direction_gate shaft={r.modifier.shaft} "
                        f"out of range [0, {self.n_shafts})"
                    )
                if r.modifier.gate_id != 0:
                    errors.append(
                        f"rxn {r.id} ({r.name}): rotor_direction_gate requires gate_id=0, "
                        f"got {r.modifier.gate_id}"
                    )
            elif r.modifier.kind in ("mass_action", "power_binding", "precursor_renewal"):
                if r.modifier.gate_id != 0:
                    errors.append(
                        f"rxn {r.id} ({r.name}): modifier kind {r.modifier.kind!r} requires "
                        f"gate_id=0, got {r.modifier.gate_id}"
                    )
                if r.modifier.kind == "power_binding":
                    if isinstance(r.modifier.exponent, bool) or r.modifier.exponent not in (1, 2):
                        errors.append(
                            f"rxn {r.id} ({r.name}): power_binding exponent must be 1 or 2, "
                            f"got {r.modifier.exponent!r}"
                        )
                    elif (
                        self.signaling.power_binding_enabled
                        and r.modifier.exponent != self.signaling.binding_exponent
                    ):
                        errors.append(
                            f"rxn {r.id} ({r.name}): power_binding exponent={r.modifier.exponent} "
                            "disagrees with signaling.binding_exponent="
                            f"{self.signaling.binding_exponent}"
                        )
            if not (
                math.isfinite(r.k_fwd)
                and math.isfinite(r.k_rev)
                and r.k_fwd >= 0.0
                and r.k_rev >= 0.0
            ):
                errors.append(f"rxn {r.id} ({r.name}): negative or non-finite rate constants")
                all_neutral = False
            for idx in (*r.reactants, *r.products):
                if idx < 0 or idx >= self.n_species_total:
                    rxn_species_valid = False
                    errors.append(f"rxn {r.id} ({r.name}): species index {idx} out of range")
            if len(valences) == self.n_species_total and all(
                0 <= idx < self.n_species_total for idx in (*r.reactants, *r.products)
            ):
                q_lhs = sum(valences[i] for i in r.reactants)
                q_rhs = sum(valences[i] for i in r.products)
                max_q_err = max(max_q_err, abs(q_rhs - q_lhs))
            in_write_block = write_range_valid and (sr.write_first <= rxn_pos < sr.write_end)
            if not in_write_block and r.modifier.kind == "site_write_erase":
                errors.append(
                    f"rxn {r.id} ({r.name}): site_write_erase reaction lies outside "
                    f"[write_first={sr.write_first}, write_end={sr.write_end})"
                )
            if site_lo >= 0 and self.total_sites > 0 and not in_write_block:
                if any(site_lo <= idx < site_hi for idx in (*r.reactants, *r.products)):
                    non_site_hits_sites = True

        if max_q_err > 1.0e-12:
            errors.append(
                f"Reaction charge imbalance detected: max_charge_imbalance={max_q_err:.3e}"
            )
        if non_site_hits_sites:
            errors.append(
                "A non-site reaction touches species inside the covalent site hypercube block"
            )

        # Validate contiguous site classes, cofactors, and exact pair equations
        if self.n_pairs == 0:
            if len(self.signaling.writing_class) != 0 or len(self.signaling.site_access) != 0:
                errors.append(
                    "n_pairs == 0 requires empty signaling.writing_class and site_access"
                )
            if self.total_sites > 0 or sr.site_first >= 0:
                errors.append(
                    f"n_pairs == 0 requires total_sites == 0 and site_first == -1, "
                    f"got total_sites={self.total_sites}, site_first={sr.site_first}"
                )
        elif self.n_pairs > 0:
            if self.n_classes <= 0 or self.total_sites <= 0:
                errors.append("n_pairs > 0 requires n_classes > 0 and total_sites > 0")
            if sr.site_first < 0 or sr.site_first + self.total_sites > self.n_internal:
                errors.append(
                    f"Invalid site_first={sr.site_first} for total_sites={self.total_sites}, "
                    f"n_internal={self.n_internal}"
                )
            if not (0 <= sr.donor_idx < self.n_internal):
                errors.append(
                    f"n_pairs > 0 requires 0 <= signal_roles.donor_idx < {self.n_internal}, "
                    f"got {sr.donor_idx}"
                )
            if not (0 <= sr.byproduct_idx < self.n_internal):
                errors.append(
                    f"n_pairs > 0 requires 0 <= signal_roles.byproduct_idx < {self.n_internal}, "
                    f"got {sr.byproduct_idx}"
                )
            if not (0 <= sr.erase_cosubstrate_idx < self.n_species_total):
                errors.append(
                    f"n_pairs > 0 requires 0 <= signal_roles.erase_cosubstrate_idx < "
                    f"{self.n_species_total}, got {sr.erase_cosubstrate_idx}"
                )
            if not (0 <= sr.erase_product_idx < self.n_internal):
                errors.append(
                    f"n_pairs > 0 requires 0 <= signal_roles.erase_product_idx < "
                    f"{self.n_internal}, got {sr.erase_product_idx}"
                )
            if sr.donor_idx == sr.byproduct_idx:
                errors.append("signal_roles.donor_idx must differ from byproduct_idx")
            if sr.erase_cosubstrate_idx == sr.erase_product_idx:
                errors.append(
                    "signal_roles.erase_cosubstrate_idx must differ from erase_product_idx"
                )
            if site_lo >= 0 and self.total_sites > 0:
                for cname, cidx in (
                    ("donor_idx", sr.donor_idx),
                    ("byproduct_idx", sr.byproduct_idx),
                    ("erase_cosubstrate_idx", sr.erase_cosubstrate_idx),
                    ("erase_product_idx", sr.erase_product_idx),
                ):
                    if site_lo <= cidx < site_hi:
                        errors.append(
                            f"signal_roles.{cname}={cidx} must not lie inside site block "
                            f"[{site_lo}, {site_hi})"
                        )
            if (
                len(self.signaling.writing_class) != 2 * self.n_pairs
                or len(self.signaling.site_access) != 2 * self.n_pairs
            ):
                errors.append(
                    "signaling.writing_class and site_access lengths must equal 2 * n_pairs"
                )
            elif self.n_classes > 0 and self.total_sites > 0:
                pair_cls = np.array(
                    [int(self.signaling.writing_class[2 * p]) for p in range(self.n_pairs)],
                    dtype=np.int32,
                )
                if np.any(np.diff(pair_cls) < 0):
                    errors.append(
                        "Site write/erase pairs must be grouped in non-decreasing class order"
                    )
                if int(pair_cls.min()) < 0 or int(pair_cls.max()) >= self.n_classes:
                    errors.append("Site write/erase pair class index out of range")
                cls_site_off: list[int] = []
                cls_site_cnt: list[int] = []
                off = 0
                for cls_id, cnt in enumerate(self.signaling.class_site_counts):
                    cnt_i = int(cnt)
                    cls_site_off.append(off)
                    cls_site_cnt.append(cnt_i)
                    if (
                        len(self.signaling.mark_class) == self.total_sites
                        and cnt_i > 0
                        and not np.all(self.signaling.mark_class[off : off + cnt_i] == cls_id)
                    ):
                        errors.append(f"Site mark_class block for class {cls_id} is not contiguous")
                    off += cnt_i
                if write_range_valid and site_lo >= 0:
                    for p in range(self.n_pairs):
                        j = 2 * p
                        rw = self.reactions[sr.write_first + j]
                        re = self.reactions[sr.write_first + j + 1]
                        cls_w = int(self.signaling.writing_class[j])
                        cls_e = int(self.signaling.writing_class[j + 1])
                        if cls_w != cls_e:
                            errors.append(
                                f"Site pair {p}: writing_class[{j}]={cls_w} != "
                                f"writing_class[{j + 1}]={cls_e}"
                            )
                        if rw.modifier.kind != "site_write_erase" or rw.modifier.direction != 0:
                            errors.append(
                                f"Site pair {p} write rxn {rw.id} ({rw.name}): expected "
                                f"modifier kind='site_write_erase', direction=0; got "
                                f"kind={rw.modifier.kind!r}, direction={rw.modifier.direction}"
                            )
                        if re.modifier.kind != "site_write_erase" or re.modifier.direction != 1:
                            errors.append(
                                f"Site pair {p} erase rxn {re.id} ({re.name}): expected "
                                f"modifier kind='site_write_erase', direction=1; got "
                                f"kind={re.modifier.kind!r}, direction={re.modifier.direction}"
                            )
                        if rw.modifier.gate_id != 0 or re.modifier.gate_id != 0:
                            errors.append(
                                f"Site pair {p}: write/erase modifiers must have gate_id=0"
                            )
                        if rw.modifier.team_class != cls_w or re.modifier.team_class != cls_w:
                            errors.append(
                                f"Site pair {p}: reaction team_class "
                                f"({rw.modifier.team_class}, {re.modifier.team_class}) disagrees "
                                f"with signaling.writing_class ({cls_w}, {cls_e})"
                            )
                        acc_w = float(self.signaling.site_access[j])
                        acc_e = float(self.signaling.site_access[j + 1])
                        if not (math.isfinite(acc_w) and acc_w >= 0.0) or not math.isclose(
                            rw.modifier.site_access, acc_w, rel_tol=0.0, abs_tol=1e-12
                        ):
                            errors.append(
                                f"Site pair {p} write rxn {rw.id}: modifier.site_access="
                                f"{rw.modifier.site_access} disagrees with site_access[{j}]={acc_w}"
                            )
                        if not (math.isfinite(acc_e) and acc_e >= 0.0) or not math.isclose(
                            re.modifier.site_access, acc_e, rel_tol=0.0, abs_tol=1e-12
                        ):
                            errors.append(
                                f"Site pair {p} erase rxn {re.id}: modifier.site_access="
                                f"{re.modifier.site_access} disagrees with "
                                f"site_access[{j + 1}]={acc_e}"
                            )
                        if len(rw.reactants) != 2 or len(rw.products) != 2:
                            errors.append(
                                f"Site pair {p} write rxn {rw.id} ({rw.name}): must have exact "
                                f"stoichiometry (lo_site, donor) -> (hi_site, byproduct), got "
                                f"{rw.reactants} -> {rw.products}"
                            )
                            continue
                        if len(re.reactants) != 2 or len(re.products) != 2:
                            errors.append(
                                f"Site pair {p} erase rxn {re.id} ({re.name}): must have exact "
                                f"stoichiometry (hi_site, erase_cosubstrate) -> "
                                f"(lo_site, erase_product), got {re.reactants} -> {re.products}"
                            )
                            continue
                        lo_sp = rw.reactants[0]
                        hi_sp = rw.products[0]
                        if rw.reactants != (lo_sp, sr.donor_idx) or rw.products != (
                            hi_sp,
                            sr.byproduct_idx,
                        ):
                            errors.append(
                                f"Site pair {p} write rxn {rw.id} ({rw.name}): cofactors do not "
                                f"match (lo, donor={sr.donor_idx}) -> "
                                f"(hi, byproduct={sr.byproduct_idx}); got "
                                f"{rw.reactants} -> {rw.products}"
                            )
                        if re.reactants != (hi_sp, sr.erase_cosubstrate_idx) or re.products != (
                            lo_sp,
                            sr.erase_product_idx,
                        ):
                            errors.append(
                                f"Site pair {p} erase rxn {re.id} ({re.name}): endpoints/cofactors "
                                f"({re.reactants} -> {re.products}) do not match exact reverse of "
                                f"write rxn {rw.id} (expected "
                                f"({hi_sp}, {sr.erase_cosubstrate_idx}) -> "
                                f"({lo_sp}, {sr.erase_product_idx}))"
                            )
                        if lo_sp == hi_sp:
                            errors.append(
                                f"Site pair {p} has identical lo and hi site species {lo_sp}"
                            )
                        if not (site_lo <= lo_sp < site_hi and site_lo <= hi_sp < site_hi):
                            errors.append(
                                f"Site pair {p} endpoints ({lo_sp}, {hi_sp}) "
                                f"outside site block [{site_lo}, {site_hi})"
                            )
                        elif 0 <= cls_w < self.n_classes:
                            cls_lo = sr.site_first + cls_site_off[cls_w]
                            cls_hi = cls_lo + cls_site_cnt[cls_w]
                            if not (cls_lo <= lo_sp < cls_hi and cls_lo <= hi_sp < cls_hi):
                                errors.append(
                                    f"Site pair {p} endpoints ({lo_sp}, {hi_sp}) lie outside "
                                    f"declared class {cls_w} site slice [{cls_lo}, {cls_hi}) "
                                    f"(class-local indices ({lo_sp - cls_lo}, {hi_sp - cls_lo}))"
                                )
                            elif len(self.signaling.mark_class) == self.total_sites:
                                mc_lo = int(self.signaling.mark_class[lo_sp - sr.site_first])
                                mc_hi = int(self.signaling.mark_class[hi_sp - sr.site_first])
                                if mc_lo != cls_w or mc_hi != cls_w:
                                    errors.append(
                                        f"Site pair {p} endpoints ({lo_sp}, {hi_sp}) mark_class "
                                        f"({mc_lo}, {mc_hi}) != declared pair class {cls_w}"
                                    )

        # Check stoichiometry vs inventory rows (if supplied)
        max_inv_err = 0.0
        if self.inventory_matrix is not None and self.inventory_matrix.size > 0:
            if (
                self.inventory_matrix.ndim != 2
                or self.inventory_matrix.shape[1] != self.n_internal
            ):
                errors.append(
                    f"inventory_matrix shape {self.inventory_matrix.shape} incompatible with "
                    f"n_internal={self.n_internal}"
                )
            elif rxn_ids_valid and rxn_species_valid:
                stoich = self.stoichiometry_internal()
                max_inv_err = float(np.max(np.abs(self.inventory_matrix @ stoich)))
                if max_inv_err > 1.0e-12:
                    errors.append(f"Moiety/protein inventory imbalance: {max_inv_err:.3e}")

        # Check active cycle consistency between declarative specs and lowered arrays
        if self.inside_nu.shape != (self.n_cycles, self.n_pools):
            errors.append(
                f"inside_nu shape {self.inside_nu.shape} != ({self.n_cycles}, {self.n_pools})"
            )
        if self.outside_nu.shape != (self.n_cycles, self.n_pools):
            errors.append(
                f"outside_nu shape {self.outside_nu.shape} != ({self.n_cycles}, {self.n_pools})"
            )
        km_rank_ok = self.km.ndim == 2 and self.km.shape[0] == self.n_cycles
        if not km_rank_ok:
            errors.append(
                f"km must be rank-2 with shape ({self.n_cycles}, nk), got shape {self.km.shape}"
            )
        sat_dtype_ok = bool(np.issubdtype(self.sat_index.dtype, np.integer))
        if not sat_dtype_ok:
            errors.append(
                f"sat_index must have an integer dtype, got {self.sat_index.dtype}"
            )
        sat_rank_ok = self.sat_index.ndim == 2 and self.sat_index.shape[0] == self.n_cycles
        if not sat_rank_ok:
            errors.append(
                f"sat_index must be rank-2 with shape ({self.n_cycles}, nk), "
                f"got shape {self.sat_index.shape}"
            )
        elif km_rank_ok and self.sat_index.shape != self.km.shape:
            errors.append(
                f"sat_index shape {self.sat_index.shape} != km shape {self.km.shape}"
            )
        km_sat_shapes_ok = (
            km_rank_ok and sat_rank_ok and sat_dtype_ok and self.sat_index.shape == self.km.shape
        )
        for k, c in enumerate(self.cycles):
            if c.id != k:
                errors.append(f"cycles[{k}] ({c.name}) has non-contiguous id={c.id}")
            declared_sat: list[tuple[int, float]] = []
            declared_sat_valid = True
            for sat_entry in c.saturation:
                if len(sat_entry) != 2:
                    errors.append(
                        f"Cycle {k} ({c.name}) malformed saturation entry {sat_entry!r}"
                    )
                    declared_sat_valid = False
                    continue
                spec_sid, spec_km = sat_entry
                if isinstance(spec_sid, (bool, np.bool_)) or not isinstance(
                    spec_sid, (int, np.integer)
                ):
                    errors.append(
                        f"Cycle {k} ({c.name}) declared saturation index must be int, "
                        f"got {spec_sid!r}"
                    )
                    declared_sat_valid = False
                    continue
                if isinstance(spec_km, (bool, np.bool_)) or not isinstance(
                    spec_km, (int, float, np.integer, np.floating)
                ):
                    errors.append(
                        f"Cycle {k} ({c.name}) declared saturation Km={spec_km!r} "
                        "must be a finite positive number"
                    )
                    declared_sat_valid = False
                    continue
                spec_sid_i = int(spec_sid)
                spec_km_f = float(spec_km)
                if not (0 <= spec_sid_i < 2 * self.n_pools):
                    errors.append(
                        f"Cycle {k} ({c.name}) declared saturation index {spec_sid_i} "
                        f"out of range [0, {2 * self.n_pools})"
                    )
                    declared_sat_valid = False
                if not (math.isfinite(spec_km_f) and spec_km_f > 0.0):
                    errors.append(
                        f"Cycle {k} ({c.name}) declared saturation Km={spec_km!r} "
                        "must be finite and strictly positive"
                    )
                    declared_sat_valid = False
                declared_sat.append((spec_sid_i, spec_km_f))

            if k < self.n_cycles:
                cap_arr = float(self.capacity[k])
                sh_arr = float(self.share[k])
                if c.active != (cap_arr != 0.0):
                    errors.append(
                        f"Cycle {k} ({c.name}) active={c.active} disagrees with "
                        f"lowered capacity[{k}]={cap_arr}"
                    )
                for field_nm, spec_v, arr_v in (
                    ("capacity", c.capacity, cap_arr),
                    ("share", c.share, sh_arr),
                    ("drive0", c.drive0, float(self.drive0[k])),
                    ("charge_nu", c.charge_nu, float(self.charge_nu[k])),
                    ("outside_activity", c.outside_activity, float(self.outside_activity[k])),
                ):
                    if not (
                        math.isfinite(spec_v)
                        and math.isfinite(arr_v)
                        and math.isclose(spec_v, arr_v, rel_tol=0.0, abs_tol=1e-12)
                    ):
                        errors.append(
                            f"Cycle {k} ({c.name}) {field_nm}={spec_v} disagrees with "
                            f"lowered array {arr_v}"
                        )
                if self.inside_nu.shape == (self.n_cycles, self.n_pools):
                    spec_in = np.zeros(self.n_pools, dtype=np.float64)
                    for pidx, nu_v in c.inside_nu:
                        if not (0 <= pidx < self.n_pools and math.isfinite(nu_v)):
                            errors.append(
                                f"Cycle {k} ({c.name}) invalid inside_nu entry ({pidx}, {nu_v})"
                            )
                        else:
                            spec_in[pidx] += float(nu_v)
                    if not np.allclose(spec_in, self.inside_nu[k], rtol=0.0, atol=1e-12):
                        errors.append(
                            f"Cycle {k} ({c.name}) inside_nu disagrees with lowered array"
                        )
                if self.outside_nu.shape == (self.n_cycles, self.n_pools):
                    spec_out = np.zeros(self.n_pools, dtype=np.float64)
                    for pidx, nu_v in c.outside_nu:
                        if not (0 <= pidx < self.n_pools and math.isfinite(nu_v)):
                            errors.append(
                                f"Cycle {k} ({c.name}) invalid outside_nu entry ({pidx}, {nu_v})"
                            )
                        else:
                            spec_out[pidx] += float(nu_v)
                    if not np.allclose(spec_out, self.outside_nu[k], rtol=0.0, atol=1e-12):
                        errors.append(
                            f"Cycle {k} ({c.name}) outside_nu disagrees with lowered array"
                        )
                if km_sat_shapes_ok:
                    table_sat: list[tuple[int, float]] = []
                    for m in range(self.nk):
                        km_v = float(self.km[k, m])
                        sid = int(self.sat_index[k, m])
                        if not math.isfinite(km_v) or km_v < 0.0:
                            errors.append(
                                f"Cycle {k} ({c.name}) invalid km[{k},{m}]={km_v!r} "
                                "(must be finite and non-negative)"
                            )
                        elif km_v > 0.0:
                            if not (0 <= sid < 2 * self.n_pools):
                                errors.append(
                                    f"Cycle {k} ({c.name}) sat_index[{k},{m}]={sid} "
                                    f"out of range [0, {2 * self.n_pools})"
                                )
                            table_sat.append((sid, km_v))
                        elif sid != -1 and not (0 <= sid < 2 * self.n_pools):
                            errors.append(
                                f"Cycle {k} ({c.name}) inactive sat_index[{k},{m}]={sid} "
                                f"must be -1 or in [0, {2 * self.n_pools})"
                            )
                    if declared_sat_valid:
                        if len(declared_sat) != len(table_sat):
                            errors.append(
                                f"Cycle {k} ({c.name}) declared {len(declared_sat)} saturation "
                                f"terms {declared_sat!r} but km/sat_index table has "
                                f"{len(table_sat)} active terms {table_sat!r}"
                            )
                        else:
                            for t_idx, ((sp_sid, sp_km), (tb_sid, tb_km)) in enumerate(
                                zip(declared_sat, table_sat, strict=True)
                            ):
                                if sp_sid != tb_sid or not math.isclose(
                                    sp_km, tb_km, rel_tol=1.0e-12, abs_tol=0.0
                                ):
                                    errors.append(
                                        f"Cycle {k} ({c.name}) saturation term {t_idx} mismatch: "
                                        f"declared ({sp_sid}, {sp_km!r}) != "
                                        f"table ({tb_sid}, {tb_km!r})"
                                    )
                if (c.active or cap_arr != 0.0) and not (sh_arr > 0.0 and c.share > 0.0):
                    errors.append(
                        f"Active cycle {k} ({c.name}) requires positive share, "
                        f"got spec={c.share!r}, lowered={sh_arr!r}"
                    )
                if sh_arr < 0.0:
                    errors.append(f"Cycle {k} ({c.name}) has negative lowered share={sh_arr!r}")
            elif c.active and not (
                c.share > 0.0 and math.isfinite(c.capacity) and math.isfinite(c.drive0)
            ):
                errors.append(f"Active cycle {c.id} ({c.name}) has invalid share/capacity/drive0")

        # Optional Hook A/B/C static verification
        errors.extend(
            verify_ion_readout_params(
                ion_readout_mode=self.signaling.ion_readout_mode,
                elec_ref=self.signaling.ion_readout_elec_ref,
                bound_ref=self.signaling.ion_readout_bound_ref,
                elec_weight=self.signaling.ion_readout_elec_weight,
                bound_weight=self.signaling.ion_readout_bound_weight,
                proton_bound_idx=sr.proton_bound_idx,
                proton_free_idx=sr.proton_free_idx,
                pmf_team_class=sr.pmf_team_class,
                n_internal=self.n_internal,
                n_classes=self.n_classes,
            )
        )
        if self.coupled_activity_lut is not None:
            if not isinstance(self.coupled_activity_lut, CoupledActivityLutSpec):
                errors.append(
                    "coupled_activity_lut must be a CoupledActivityLutSpec or None, "
                    f"got {type(self.coupled_activity_lut).__name__}"
                )
            else:
                errors.extend(self.coupled_activity_lut.verify(self.n_classes))
                notes.append(
                    f"Hook A coupled_activity_lut enabled: bins={self.coupled_activity_lut.bins}, "
                    f"degree={self.coupled_activity_lut.degree}, "
                    f"fallback={self.coupled_activity_lut.fallback_mode}."
                )
        if self.stokes_pivot is not None:
            if not isinstance(self.stokes_pivot, StokesPivotSpec):
                errors.append(
                    "stokes_pivot must be a StokesPivotSpec or None, "
                    f"got {type(self.stokes_pivot).__name__}"
                )
            else:
                errors.extend(self.stokes_pivot.verify(self.n_shafts))
                notes.append(
                    f"Hook B stokes_pivot enabled: tau={self.stokes_pivot.viscoelastic_tau_s:g}s, "
                    f"stiffness={self.stokes_pivot.viscoelastic_stiffness:g}."
                )
        if self.discrete_jumps is not None:
            if not isinstance(self.discrete_jumps, DiscreteJumpSpec):
                errors.append(
                    "discrete_jumps must be a DiscreteJumpSpec or None, "
                    f"got {type(self.discrete_jumps).__name__}"
                )
            else:
                dj = self.discrete_jumps
                dj_errs = dj.verify(
                    n_internal=self.n_internal,
                    n_species_total=self.n_species_total,
                    n_classes=self.n_classes,
                    n_reactions=self.n_reactions,
                    reactions=self.reactions,
                    signal0=self.signal0,
                    capacitor_ions=self.capacitor.ions,
                    signal_mu=self.signal_mu,
                )
                errors.extend(dj_errs)
                if not dj_errs:
                    has_site_pairs = (
                        self.n_pairs > 0
                        and sr.write_first >= 0
                        and sr.write_end > sr.write_first
                    )
                    is_evolving = dj.remainder_mode == "evolving"
                    if not dj.replaces_continuous_site_pairs and dj.omitted_site_pair_rxn_ids:
                        errors.append(
                            "Hook C omitted_site_pair_rxn_ids may only be specified when "
                            "replaces_continuous_site_pairs=True"
                        )
                    if has_site_pairs and dj.replaces_continuous_site_pairs:
                        site_rxn_ids = set(range(sr.write_first, sr.write_end))
                        covered_site_rxns = {
                            int(dj.parent_rxn_id[ch_i])
                            for ch_i in range(dj.n_jump_channels)
                            if int(dj.parent_rxn_id[ch_i]) in site_rxn_ids
                        }
                        omitted_set = set(int(oid) for oid in dj.omitted_site_pair_rxn_ids)
                        invalid_omitted = sorted(omitted_set - site_rxn_ids)
                        if invalid_omitted:
                            errors.append(
                                f"Hook C omitted_site_pair_rxn_ids {invalid_omitted} lie outside "
                                f"site-pair reaction range [{sr.write_first}, {sr.write_end})"
                            )
                        overlap_omitted = sorted(omitted_set & covered_site_rxns)
                        if overlap_omitted:
                            errors.append(
                                f"Hook C omitted_site_pair_rxn_ids {overlap_omitted} are also "
                                "mapped by active discrete_jumps channels"
                            )
                        unaccounted = sorted(site_rxn_ids - covered_site_rxns - omitted_set)
                        if unaccounted:
                            errors.append(
                                "Hook C replaces_continuous_site_pairs=True disables continuous "
                                f"site-pair reactions {unaccounted} that are neither mapped to "
                                "discrete_jumps channels nor explicitly declared in "
                                "omitted_site_pair_rxn_ids"
                            )
                        elif dj.omitted_site_pair_rxn_ids:
                            notes.append(
                                "Hook C explicitly omitted continuous site-pair reactions: "
                                f"{list(dj.omitted_site_pair_rxn_ids)}."
                            )
                    if has_site_pairs and not dj.replaces_continuous_site_pairs and not is_evolving:
                        for ch_i in range(dj.n_jump_channels):
                            prid = int(dj.parent_rxn_id[ch_i])
                            if sr.write_first <= prid < sr.write_end:
                                errors.append(
                                    f"Hook C discrete_jumps channel {ch_i} references site-pair "
                                    f"reaction {prid} in [{sr.write_first}, {sr.write_end}) while "
                                    "replaces_continuous_site_pairs=False"
                                )
                    if not is_evolving:
                        disc_sp_set = {int(s) for s in dj.species_indices}
                        suppressed_exch_lo = -1
                        suppressed_exch_hi = -1
                        if (
                            isinstance(self.switch_rings, SwitchRingSpec)
                            and self.switch_rings.continuous_ring_exchange_disabled
                            and sr.exchange_first >= 0
                            and sr.exchange_stride > 0
                        ):
                            suppressed_exch_lo = int(sr.exchange_first)
                            suppressed_exch_hi = int(
                                sr.exchange_first + self.n_shafts * sr.exchange_stride
                            )
                        for r in self.reactions:
                            if (
                                dj.replaces_continuous_site_pairs
                                and has_site_pairs
                                and sr.write_first <= r.id < sr.write_end
                            ):
                                continue
                            if (
                                suppressed_exch_lo >= 0
                                and suppressed_exch_lo <= r.id < suppressed_exch_hi
                            ):
                                continue
                            net_nu: dict[int, int] = {}
                            for sp in r.reactants:
                                isp = int(sp)
                                if isp < self.n_internal:
                                    net_nu[isp] = net_nu.get(isp, 0) - 1
                            for sp in r.products:
                                isp = int(sp)
                                if isp < self.n_internal:
                                    net_nu[isp] = net_nu.get(isp, 0) + 1
                            for sp, dnu in sorted(net_nu.items()):
                                if dnu != 0 and sp in disc_sp_set:
                                    errors.append(
                                        f"Hook C discrete_jumps species {sp} is also modified by "
                                        f"active continuous reaction {r.id} ({r.name}); continuous "
                                        "ODE deltas would be overwritten by discrete copies*quantum"
                                    )
                notes.append(
                    f"Hook C discrete_jumps enabled: {dj.n_jump_species} species, "
                    f"{dj.n_jump_channels} channels, "
                    f"remainder_mode={dj.remainder_mode!r}, "
                    f"chemistry_integrator={dj.chemistry_integrator!r}, "
                    f"replaces_site_pairs={dj.replaces_continuous_site_pairs}."
                )
                if dj.ring_binding_jumps is not None:
                    rbj = dj.ring_binding_jumps
                    if not isinstance(rbj, CooperativeRingJumpSpec):
                        errors.append(
                            "discrete_jumps.ring_binding_jumps must be a CooperativeRingJumpSpec "
                            f"or None, got {type(rbj).__name__}"
                        )
                    elif not isinstance(self.switch_rings, SwitchRingSpec):
                        errors.append(
                            "CooperativeRingJumpSpec requires Hook D switch_rings to be enabled"
                        )
                    else:
                        sw_r = self.switch_rings
                        if not sw_r.allow_zero_ring_species:
                            errors.append(
                                "CooperativeRingJumpSpec requires "
                                "SwitchRingSpec.allow_zero_ring_species=True"
                            )
                        if not sw_r.continuous_ring_exchange_disabled:
                            errors.append(
                                "CooperativeRingJumpSpec requires "
                                "SwitchRingSpec.continuous_ring_exchange_disabled=True"
                            )
                        if sw_r.ring_occupancy_mode != "complement_empty":
                            errors.append(
                                "CooperativeRingJumpSpec requires "
                                "SwitchRingSpec.ring_occupancy_mode='complement_empty', got "
                                f"{sw_r.ring_occupancy_mode!r}"
                            )
                        if sw_r.refresh_transition_mode != "boltzmann_ring_flip":
                            errors.append(
                                "CooperativeRingJumpSpec requires "
                                "SwitchRingSpec.refresh_transition_mode='boltzmann_ring_flip', got "
                                f"{sw_r.refresh_transition_mode!r}"
                            )
                        if sw_r.refresh_couple_direction_log:
                            if sw_r.switch_table_mode != "conformational":
                                errors.append(
                                    "CooperativeRingJumpSpec with "
                                    "refresh_couple_direction_log=True requires "
                                    "SwitchRingSpec.switch_table_mode='conformational' so "
                                    "switch_log_table defines a single-valued state potential, "
                                    f"got {sw_r.switch_table_mode!r}"
                                )
                        else:
                            _, dl_errs = extract_uncoupled_coop_direction_dL(sw_r)
                            errors.extend(dl_errs)
                        errors.extend(
                            rbj.verify(
                                n_shafts=self.n_shafts,
                                n_internal=self.n_internal,
                                n_species_total=self.n_species_total,
                                n_reactions=self.n_reactions,
                                ring_first=sr.ring_first,
                                exchange_first=sr.exchange_first,
                                exchange_stride=sr.exchange_stride,
                                max_ring_sites=sw_r.max_ring_sites,
                                molecule_quantum_uM=dj.molecule_quantum_uM,
                                unit_to_uM=self.motor.unit_to_uM,
                                jump_species_indices=dj.species_indices,
                                jump_prng_channel_offset=dj.prng_channel_offset,
                                n_jump_channels=dj.n_jump_channels,
                                reactions=self.reactions,
                                signal0=self.signal0,
                                signal_mu=self.signal_mu,
                                thinned_channel_mask=sw_r.thinned_channel_mask,
                            )
                        )
                        notes.append(
                            f"Hook C+D cooperative ring-binding jumps enabled: "
                            f"{rbj.n_channels} channels ({self.n_shafts} shafts x 8)."
                        )
        if self.switch_rings is not None:
            if not isinstance(self.switch_rings, SwitchRingSpec):
                errors.append(
                    "switch_rings must be a SwitchRingSpec or None, "
                    f"got {type(self.switch_rings).__name__}"
                )
            else:
                n_jch = (
                    self.discrete_jumps.n_jump_channels
                    if isinstance(self.discrete_jumps, DiscreteJumpSpec)
                    else 0
                )
                j_off = (
                    self.discrete_jumps.prng_channel_offset
                    if isinstance(self.discrete_jumps, DiscreteJumpSpec)
                    else 0
                )
                n_rjch = (
                    self.discrete_jumps.n_ring_jump_channels
                    if isinstance(self.discrete_jumps, DiscreteJumpSpec)
                    else 0
                )
                rj_off = (
                    self.discrete_jumps.ring_binding_jumps.resolved_prng_channel_offset(
                        j_off, n_jch
                    )
                    if (
                        isinstance(self.discrete_jumps, DiscreteJumpSpec)
                        and self.discrete_jumps.ring_binding_jumps is not None
                    )
                    else None
                )
                errors.extend(
                    self.switch_rings.verify(
                        self.n_shafts,
                        n_jump_channels=n_jch,
                        jump_prng_channel_offset=j_off,
                        n_ring_jump_channels=n_rjch,
                        ring_jump_prng_channel_offset=rj_off,
                        ring_first=sr.ring_first,
                        n_internal=self.n_internal,
                    )
                )
                exch_bounds_ok = (
                    sr.exchange_first >= 0
                    and sr.exchange_stride > 0
                    and sr.exchange_first + self.n_shafts * sr.exchange_stride <= self.n_reactions
                )
                if self.switch_rings.continuous_ring_exchange_disabled and not exch_bounds_ok:
                    errors.append(
                        "SwitchRingSpec.continuous_ring_exchange_disabled=True requires valid "
                        f"signal_roles.exchange_first ({sr.exchange_first}) and "
                        f"exchange_stride ({sr.exchange_stride}) covering {self.n_shafts} "
                        f"shafts within n_reactions={self.n_reactions}"
                    )
                if self.switch_rings.refresh_transition_mode == "occupancy_step":
                    if not exch_bounds_ok:
                        errors.append(
                            "SwitchRingSpec.refresh_transition_mode='occupancy_step' requires "
                            f"valid signal_roles.exchange_first ({sr.exchange_first}) and "
                            f"exchange_stride ({sr.exchange_stride}) covering {self.n_shafts} "
                            f"shafts within n_reactions={self.n_reactions}"
                        )
                    elif (
                        sr.ring_first >= 0
                        and sr.ring_first + 3 * self.n_shafts <= self.n_internal
                    ):
                        for s_i in range(self.n_shafts):
                            ex_id = sr.exchange_first + s_i * sr.exchange_stride
                            ex_rxn = self.reactions[ex_id]
                            net_stoich: dict[int, int] = {}
                            for sp_idx in ex_rxn.reactants:
                                net_stoich[int(sp_idx)] = net_stoich.get(int(sp_idx), 0) - 1
                            for sp_idx in ex_rxn.products:
                                net_stoich[int(sp_idx)] = net_stoich.get(int(sp_idx), 0) + 1
                            net_stoich = {k: v for k, v in net_stoich.items() if v != 0}
                            exp_stoich = {
                                sr.ring_first + 3 * s_i: -1,
                                sr.ring_first + 3 * s_i + 1: 1,
                            }
                            if net_stoich != exp_stoich:
                                errors.append(
                                    f"SwitchRingSpec occupancy_step reaction[{ex_id}] "
                                    f"({ex_rxn.name!r}) for shaft {s_i} must have net "
                                    f"stoichiometry {exp_stoich}, got {net_stoich}"
                                )
                if (
                    self.switch_rings.allow_zero_ring_species
                    and sr.ring_first >= 0
                    and sr.ring_first + 3 * self.n_shafts <= self.n_internal
                ):
                    ring_slots = set(range(sr.ring_first, sr.ring_first + 3 * self.n_shafts))
                    dj_replaces_sites = (
                        isinstance(self.discrete_jumps, DiscreteJumpSpec)
                        and self.discrete_jumps.replaces_continuous_site_pairs
                    )
                    offending_rxns: list[str] = []
                    for r in self.reactions:
                        rid = int(r.id)
                        if (
                            self.switch_rings.continuous_ring_exchange_disabled
                            and exch_bounds_ok
                            and sr.exchange_first
                            <= rid
                            < sr.exchange_first + self.n_shafts * sr.exchange_stride
                        ):
                            continue
                        if (
                            sr.renewal_rxn_id >= 0
                            and rid > sr.renewal_rxn_id
                            and not self.signaling.renewal_enabled
                        ):
                            continue
                        if dj_replaces_sites and (
                            (sr.write_first <= rid < sr.write_end)
                            or r.modifier.kind == "site_write_erase"
                        ):
                            continue
                        if r.k_fwd == 0.0 and r.k_rev == 0.0:
                            continue
                        net_r: dict[int, int] = {}
                        for sp_idx in r.reactants:
                            if int(sp_idx) in ring_slots:
                                net_r[int(sp_idx)] = net_r.get(int(sp_idx), 0) - 1
                        for sp_idx in r.products:
                            if int(sp_idx) in ring_slots:
                                net_r[int(sp_idx)] = net_r.get(int(sp_idx), 0) + 1
                        if any(v != 0 for v in net_r.values()):
                            offending_rxns.append(f"{rid}:{r.name}")
                    if offending_rxns:
                        errors.append(
                            "SwitchRingSpec.allow_zero_ring_species=True requires no active "
                            "continuous reactions modifying ring species slots "
                            f"[{sr.ring_first}, {sr.ring_first + 3 * self.n_shafts}); set "
                            "continuous_ring_exchange_disabled=True or zero continuous ring "
                            f"reactions (offending: {offending_rxns[:6]})"
                        )
                if (
                    sr.ring_first >= 0
                    and sr.ring_first + 3 * self.n_shafts <= self.n_internal
                    and self.signal0.shape == (self.n_internal,)
                    and math.isfinite(float(self.motor.unit_to_uM))
                    and float(self.motor.unit_to_uM) > 0.0
                ):
                    inv_unit = 1.0 / float(self.motor.unit_to_uM)
                    max_rs = int(self.switch_rings.max_ring_sites)
                    if self.switch_rings.ring_occupancy_mode == "complement_empty":
                        for s_i in range(self.n_shafts):
                            sp_idx = sr.ring_first + 3 * s_i
                            scaled = float(self.signal0[sp_idx]) * inv_unit
                            cnt = (
                                int(math.floor(scaled + 0.5))
                                if scaled >= 0.0
                                else int(math.ceil(scaled - 0.5))
                            ) if math.isfinite(scaled) else -1
                            if not (
                                math.isfinite(scaled)
                                and -1.0 <= scaled <= float(max_rs) + 1.0
                                and 0 <= cnt <= max_rs
                            ):
                                errors.append(
                                    f"SwitchRingSpec.ring_occupancy_mode='complement_empty' "
                                    f"requires shaft {s_i} empty-site count "
                                    f"llround(signal0[{sp_idx}] / unit_to_uM)={cnt} "
                                    f"(signal0={float(self.signal0[sp_idx]):g}, "
                                    f"unit_to_uM={float(self.motor.unit_to_uM):g}) in "
                                    f"[0, max_ring_sites={max_rs}]"
                                )
                    if self.switch_rings.refresh_transition_mode == "boltzmann_ring_flip":
                        for s_i in range(self.n_shafts):
                            sp_idx = sr.ring_first + 3 * s_i + 2
                            scaled = float(self.signal0[sp_idx]) * inv_unit
                            cnt = (
                                int(math.floor(scaled + 0.5))
                                if scaled >= 0.0
                                else int(math.ceil(scaled - 0.5))
                            ) if math.isfinite(scaled) else -1
                            if not (
                                math.isfinite(scaled)
                                and -1.0 <= scaled <= float(max_rs) + 1.0
                                and 0 <= cnt <= max_rs
                            ):
                                errors.append(
                                    "SwitchRingSpec.refresh_transition_mode='boltzmann_ring_flip' "
                                    f"requires shaft {s_i} bound-site count "
                                    f"llround(signal0[{sp_idx}] / unit_to_uM)={cnt} "
                                    f"(signal0={float(self.signal0[sp_idx]):g}, "
                                    f"unit_to_uM={float(self.motor.unit_to_uM):g}) in "
                                    f"[0, max_ring_sites={max_rs}]"
                                )
                notes.append(
                    f"Hook D switch_rings enabled: max_sites={self.switch_rings.max_ring_sites}, "
                    f"occ_mode={self.switch_rings.ring_occupancy_mode!r}, "
                    f"refresh_mode={self.switch_rings.refresh_transition_mode!r}, "
                    f"refresh_streams={self.switch_rings.total_refresh_streams}, "
                    f"bounds=({self.switch_rings.entry_bound_rate_s:g}, "
                    f"{self.switch_rings.exit_bound_rate_s:g}) s^-1."
                )

        n_active = sum(1 for c in self.cycles if c.active)
        notes.append(
            f"{self.n_pairs} write/erase pairs across {self.n_classes} site classes "
            f"({list(self.signaling.class_site_counts)}); {n_active} active cycles."
        )
        ok = len(errors) == 0 and all_neutral and not non_site_hits_sites
        return GraphVerificationReport(
            ok=ok,
            n_species_internal=self.n_internal,
            n_ports=self.n_ports,
            n_pools=self.n_pools,
            n_reactions=self.n_reactions,
            n_active_cycles=n_active,
            max_reactant_molecularity=max_lhs,
            max_product_molecularity=max_rhs,
            max_charge_imbalance=max_q_err,
            max_inventory_imbalance=max_inv_err,
            non_site_touches_site_hypercube=non_site_hits_sites,
            thermodynamically_neutral_modifiers=all_neutral,
            errors=tuple(errors),
            notes=tuple(notes),
        )

    # ------------------------------------------------------------------
    # Fluent immutable modifications (zero source string patching)
    # ------------------------------------------------------------------
    def _rehash(self, **updates: Any) -> FusedGraphIR:
        candidate = replace(self, **updates)
        return FusedGraphIR.create(
            name=candidate.name,
            species=candidate.species,
            pools=candidate.pools,
            reactions=candidate.reactions,
            cycles=candidate.cycles,
            pool_roles=candidate.pool_roles,
            signal_roles=candidate.signal_roles,
            capacitor=candidate.capacitor,
            motor=candidate.motor,
            signaling=candidate.signaling,
            model_initial=candidate.model_initial,
            outside=candidate.outside,
            free_kinetic0=candidate.free_kinetic0,
            mu_out=candidate.mu_out,
            gibbs_ref=candidate.gibbs_ref,
            gibbs_mu=candidate.gibbs_mu,
            pool_valence=candidate.pool_valence,
            inside_nu=candidate.inside_nu,
            outside_nu=candidate.outside_nu,
            drive0=candidate.drive0,
            charge_nu=candidate.charge_nu,
            capacity=candidate.capacity,
            share=candidate.share,
            km=candidate.km,
            sat_index=candidate.sat_index,
            outside_activity=candidate.outside_activity,
            body_mu=candidate.body_mu,
            signal0=candidate.signal0,
            start_delta=candidate.start_delta,
            signal_mu=candidate.signal_mu,
            signal_z=candidate.signal_z,
            port_map=candidate.port_map,
            port_external=candidate.port_external,
            inventory_matrix=candidate.inventory_matrix,
            coupled_activity_lut=candidate.coupled_activity_lut,
            stokes_pivot=candidate.stokes_pivot,
            discrete_jumps=candidate.discrete_jumps,
            switch_rings=candidate.switch_rings,
        )

    def with_binding_exponent(self, exponent: int) -> FusedGraphIR:
        """Return a new IR with an updated cooperative power-binding exponent (1 or 2)."""
        if exponent not in (1, 2):
            raise ValueError("Supported cooperative binding exponents: 1 or 2")
        new_sig = replace(self.signaling, binding_exponent=int(exponent))
        new_rxns = tuple(
            replace(r, modifier=replace(r.modifier, exponent=int(exponent)))
            if r.modifier.kind == "power_binding"
            else r
            for r in self.reactions
        )
        return self._rehash(
            name=f"{self.name}_exp{exponent}", signaling=new_sig, reactions=new_rxns
        )

    def with_reaction_rate_scale(self, rxn_names: Sequence[str], factor: float) -> FusedGraphIR:
        """Thermodynamically neutral scaling of both k_fwd and k_rev on named channels.

        When Hook C ``discrete_jumps`` is attached, proportionally rescales every jump
        channel mapped to a scaled parent reaction (recomputing the IR SHA-256) so
        continuous and discrete kinetics can never drift out of sync.
        """
        if not (factor > 0.0 and math.isfinite(factor)):
            raise ValueError("Rate scale factor must be finite and positive")
        fac = float(factor)
        targets = set(rxn_names)
        matched = 0
        scaled_rxn_ids: set[int] = set()
        new_rxns: list[ReactionSpec] = []
        for r in self.reactions:
            if r.name in targets:
                kf_new = r.k_fwd * fac
                kr_new = r.k_rev * fac
                if not (math.isfinite(kf_new) and math.isfinite(kr_new)):
                    raise ValueError(
                        f"Scaling reaction {r.name!r} by {fac!r} overflowed float64 rates"
                    )
                new_rxns.append(replace(r, k_fwd=kf_new, k_rev=kr_new))
                scaled_rxn_ids.add(int(r.id))
                matched += 1
            else:
                new_rxns.append(r)
        if matched != len(targets):
            raise ValueError(f"Expected {len(targets)} named reactions, matched {matched}")

        new_dj = self.discrete_jumps
        if new_dj is not None:
            n_rxns = len(self.reactions)
            new_rates = new_dj.rate_const.copy()
            for e in range(new_dj.n_jump_channels):
                prid = int(new_dj.parent_rxn_id[e])
                if not (0 <= prid < n_rxns):
                    raise ValueError(
                        f"Cannot scale discrete_jumps channel {e}: invalid parent_rxn_id={prid}"
                    )
                if prid in scaled_rxn_ids:
                    rc_new = float(new_rates[e]) * fac
                    if not (math.isfinite(rc_new) and rc_new >= 0.0):
                        raise ValueError(
                            f"Scaling discrete_jumps channel {e} by {fac!r} produced invalid "
                            f"rate_const={rc_new!r}"
                        )
                    new_rates[e] = rc_new
            new_dj = replace(
                new_dj, rate_const=np.ascontiguousarray(new_rates, dtype=np.float64)
            )
        return self._rehash(
            name=f"{self.name}_scale_{fac:g}",
            reactions=tuple(new_rxns),
            discrete_jumps=new_dj,
        )

    def with_workload_budget_scale(self, factor: float) -> FusedGraphIR:
        """Symmetrically scale shared covalent-modification workload budgets."""
        if not (factor > 0.0 and math.isfinite(factor)):
            raise ValueError("Budget scale factor must be finite and positive")
        scaled_budget = np.ascontiguousarray(self.signaling.budget * factor, dtype=np.float64)
        new_sig = replace(self.signaling, budget=scaled_budget)
        return self._rehash(name=f"{self.name}_budget_{factor:g}", signaling=new_sig)

    # ------------------------------------------------------------------
    # Independent vectorized CPU conservation & free-energy audit
    # ------------------------------------------------------------------
    def audit_batch(
        self,
        seed_x: np.ndarray,
        seed_delta: np.ndarray,
        final_view: np.ndarray,
        final_delta: np.ndarray,
        final_x: np.ndarray,
        final_extents: np.ndarray | None = None,
        *,
        final_cycles: np.ndarray | None = None,
        mode: Literal["study", "quick"] | None = None,
        view_row: Mapping[str, int],
        world_tol_pJ: float = 1e-11,
        inv_tol_uM: float = 1e-11,
        stoich_tol_uM: float = 1e-10,
        volt_tol_mV: float = 1e-10,
        pools_tol_mM: float = 1e-11,
        work_tol_pJ: float = 1e-11,
        fluid_heat_pJ: np.ndarray | None = None,
        hinge_heat_pJ: np.ndarray | None = None,
        elastic_storage_pJ: np.ndarray | None = None,
        seed_elastic_storage_pJ: np.ndarray | float = 0.0,
        switch_heat_pJ: np.ndarray | None = None,
        switch_dG_pJ: np.ndarray | None = None,
        final_jump_copies: np.ndarray | None = None,
        seed_jump_copies: np.ndarray | None = None,
        initial_ring_states: np.ndarray | None = None,
        final_ring_states: np.ndarray | None = None,
        initial_motor_states: np.ndarray | None = None,
        final_motor_states: np.ndarray | None = None,
        final_native_ring_states: np.ndarray | None = None,
        decoupled_native_ring: bool | None = None,
        use_direction_log: bool | None = None,
        policies: Sequence[int | str | PolicyMode] | np.ndarray | None = None,
    ) -> AuditSummary:
        """Vectorized independent CPU ledger check across B completed trajectories.

        When both ``final_extents`` and ``final_cycles`` are provided (``mode='study'``),
        bulk-pool increments and boundary work are reconstructed independently from
        cycle and reaction extents so cancelling ``heat + bath`` faults also fail closed.
        Omitted checks under ``mode='quick'`` are explicitly recorded as ``None`` in
        their fields and listed in ``unmeasured_checks``.
        """
        t0 = time.perf_counter()
        if mode is not None and mode not in ("study", "quick"):
            raise ValueError(f"audit_batch mode must be 'study', 'quick', or None, got {mode!r}")
        if mode == "study" and (final_extents is None or final_cycles is None):
            raise ValueError(
                "Study audit requires both final_extents and final_cycles "
                "(pass mode='quick' for an endpoint-only check)"
            )
        eff_mode = (
            "study"
            if (
                mode == "study"
                or (mode is None and final_extents is not None and final_cycles is not None)
            )
            else "quick"
        )

        # Strict pre-arithmetic shape & dimension validation (never allow implicit broadcasting)
        final_x_arr = np.asarray(final_x, dtype=np.float64)
        final_delta_arr = np.asarray(final_delta, dtype=np.float64)
        final_view_arr = np.asarray(final_view, dtype=np.float64)

        if (
            final_x_arr.ndim != 2
            or final_x_arr.shape[0] < 1
            or final_x_arr.shape[1] != self.n_internal
        ):
            raise ValueError(
                f"final_x must have shape (B, {self.n_internal}) with B >= 1, "
                f"got {final_x_arr.shape}"
            )
        B = int(final_x_arr.shape[0])

        if use_direction_log is not None and not isinstance(use_direction_log, (bool, np.bool_)):
            raise ValueError(
                f"use_direction_log must be a bool or None, got {use_direction_log!r}"
            )
        pol_arr_aud: np.ndarray | None = None
        if policies is not None:
            if isinstance(policies, (str, bytes, bytearray)):
                raise ValueError("policies must be a 1D sequence or ndarray of length B")
            if isinstance(policies, np.ndarray):
                if policies.ndim != 1 or policies.shape != (B,) or policies.dtype == np.bool_:
                    raise ValueError(
                        f"policies must be a 1D non-bool array of length {B}, got "
                        f"shape={policies.shape}, dtype={policies.dtype}"
                    )
                pol_items_aud = policies.tolist()
            else:
                pol_items_aud = list(policies)
                if len(pol_items_aud) != B:
                    raise ValueError(f"policies length {len(pol_items_aud)} != expected {B}")
            pol_arr_aud = np.array(
                [int(parse_policy_mode(p)) for p in pol_items_aud], dtype=np.int32
            )

        decoupled_native_opt: bool | None = None
        if decoupled_native_ring is not None:
            if not isinstance(decoupled_native_ring, (bool, np.bool_)):
                raise ValueError(
                    "decoupled_native_ring must be a bool or None, "
                    f"got {decoupled_native_ring!r}"
                )
            decoupled_native_opt = bool(decoupled_native_ring)
        if decoupled_native_opt is True:
            if self.switch_rings is None:
                raise ValueError(
                    "decoupled_native_ring=True requires FusedGraphIR.switch_rings to be enabled"
                )
            if use_direction_log is not None and not bool(use_direction_log):
                raise ValueError(
                    "decoupled_native_ring=True contradicts use_direction_log=False in audit_batch"
                )
            if pol_arr_aud is not None and not bool(
                np.any(pol_arr_aud == int(PolicyMode.IMPOSED_DIRECTION_TAPE))
            ):
                raise ValueError(
                    "decoupled_native_ring=True requires at least one "
                    "PolicyMode.IMPOSED_DIRECTION_TAPE policy in audit_batch"
                )
        if final_native_ring_states is not None:
            if self.switch_rings is None:
                raise ValueError(
                    "final_native_ring_states requires FusedGraphIR.switch_rings to be enabled"
                )
            if decoupled_native_opt is False:
                raise ValueError(
                    "final_native_ring_states contradicts decoupled_native_ring=False in "
                    "audit_batch"
                )

        seed_x_raw = np.asarray(seed_x)
        if seed_x_raw.dtype == np.bool_:
            raise ValueError("seed_x must have a numeric dtype, got bool")
        seed_x_arr = np.asarray(seed_x_raw, dtype=np.float64)
        seed_delta_raw = np.asarray(seed_delta)
        if seed_delta_raw.dtype == np.bool_:
            raise ValueError("seed_delta must have a numeric dtype, got bool")
        seed_delta_arr = np.asarray(seed_delta_raw, dtype=np.float64)

        if seed_x_arr.shape not in ((self.n_internal,), (B, self.n_internal)):
            raise ValueError(
                f"seed_x shape {seed_x_arr.shape} != expected ({self.n_internal},) "
                f"or ({B}, {self.n_internal})"
            )
        seed_x_mat = seed_x_arr[None, :] if seed_x_arr.ndim == 1 else seed_x_arr
        allow_zero_ring = bool(
            self.switch_rings is not None
            and self.switch_rings.allow_zero_ring_species
            and self.signal_roles.ring_first >= 0
        )
        ring_mask = np.zeros(self.n_internal, dtype=bool)
        if allow_zero_ring:
            r0 = int(self.signal_roles.ring_first)
            r1 = min(self.n_internal, r0 + 3 * self.n_shafts)
            if r0 < r1:
                ring_mask[r0:r1] = True
        seed_pos_ok = bool(
            np.all(np.isfinite(seed_x_mat))
            and np.all(np.where(ring_mask[None, :], seed_x_mat >= 0.0, seed_x_mat > 0.0))
        )
        if not seed_pos_ok:
            raise ValueError(
                "seed_x must contain finite strictly positive concentrations"
                + (" (>= 0.0 allowed on ring slots)" if allow_zero_ring else "")
            )
        if seed_delta_arr.shape not in ((self.n_pools,), (B, self.n_pools)):
            raise ValueError(
                f"seed_delta shape {seed_delta_arr.shape} != expected ({self.n_pools},) "
                f"or ({B}, {self.n_pools})"
            )
        seed_delta_mat = seed_delta_arr[None, :] if seed_delta_arr.ndim == 1 else seed_delta_arr
        if not np.all(np.isfinite(seed_delta_mat)):
            raise ValueError("seed_delta must contain finite values")
        if not np.all((self.model_initial[None, :] + seed_delta_mat) > 0.0):
            raise ValueError("model_initial + seed_delta must be strictly positive")

        if final_delta_arr.ndim != 2 or final_delta_arr.shape != (B, self.n_pools):
            raise ValueError(
                f"final_delta shape {final_delta_arr.shape} != expected ({B}, {self.n_pools})"
            )
        if final_view_arr.ndim != 2 or final_view_arr.shape[0] != B or final_view_arr.shape[1] < 1:
            raise ValueError(
                f"final_view must have shape ({B}, >=1), got {final_view_arr.shape}"
            )

        extents_arr: np.ndarray | None = None
        if final_extents is not None:
            extents_arr = np.asarray(final_extents, dtype=np.float64)
            if extents_arr.ndim != 2 or extents_arr.shape != (B, self.n_reactions):
                raise ValueError(
                    f"final_extents shape {extents_arr.shape} != expected ({B}, {self.n_reactions})"
                )
        cycles_arr: np.ndarray | None = None
        if final_cycles is not None:
            cycles_arr = np.asarray(final_cycles, dtype=np.float64)
            if cycles_arr.ndim != 2 or cycles_arr.shape != (B, self.n_cycles):
                raise ValueError(
                    f"final_cycles shape {cycles_arr.shape} != expected ({B}, {self.n_cycles})"
                )

        if self.inventory_matrix is not None and self.inventory_matrix.size > 0:
            if (
                self.inventory_matrix.ndim != 2
                or self.inventory_matrix.shape[1] != self.n_internal
            ):
                raise ValueError(
                    f"inventory_matrix shape {self.inventory_matrix.shape} incompatible with "
                    f"n_internal={self.n_internal}"
                )

        required_view_keys = [
            "voltage_mV",
            "body_heat_pJ",
            "reaction_heat_pJ",
            "shaft_work_pJ",
            "bath_pJ",
            "additional_bath_pJ",
            "minimum_energy_ratio",
            "minimum_biochemical_uM",
        ]
        if extents_arr is not None and cycles_arr is not None:
            required_view_keys.extend(
                ("leak_mM", "shaft_mM", "reference_log_substrate", "molecular_log_substrate")
            )
        optional_view_keys = (
            "minimum_pool_mM",
            "minimum_acceptor_mM",
            "minimum_step_heat_pJ",
            "energy_ratio",
        )
        n_view_cols = int(final_view_arr.shape[1])

        def _view_col(name: str) -> np.ndarray:
            if name not in view_row:
                raise ValueError(f"view_row missing required column {name!r}")
            idx = view_row[name]
            if isinstance(idx, (bool, np.bool_)) or not isinstance(idx, (int, np.integer)):
                raise ValueError(f"view_row[{name!r}] must be an integer index, got {idx!r}")
            idx_i = int(idx)
            if not (0 <= idx_i < n_view_cols):
                raise ValueError(
                    f"view_row[{name!r}]={idx_i} out of bounds for final_view with "
                    f"{n_view_cols} columns"
                )
            return final_view_arr[:, idx_i]

        required_cols = {k: _view_col(k) for k in required_view_keys}
        optional_cols = {k: _view_col(k) for k in optional_view_keys if k in view_row}

        unmeasured: list[str] = []

        # 1. Moiety / protein inventories (if provided)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            inv_err = 0.0
            if self.inventory_matrix is not None and self.inventory_matrix.size > 0:
                inv_err = float(
                    np.max(np.abs((final_x_arr - seed_x_mat) @ self.inventory_matrix.T))
                )

            # 2. Full reaction stoichiometry closure (when extents tracked)
            stoich_err: float | None
            if extents_arr is not None:
                recon_x = seed_x_mat + extents_arr @ self.stoichiometry_internal().T
                stoich_err = float(np.max(np.abs(final_x_arr - recon_x)))
            else:
                stoich_err = None
                unmeasured.append("stoich_uM")

            # 3. Membrane charge & voltage relation Q = C * delta_psi
            cap = self.capacitor
            sig_charge = 0.001 * ((final_x_arr - self.signal0[None, :]) @ self.signal_z)
            voltage = cap.v0 + cap.voltage_scale * (
                final_delta_arr @ self.pool_valence + sig_charge
            )
            volt_err_mV = float(np.max(np.abs(voltage * 1000.0 - required_cols["voltage_mV"])))

            # 4. Independent pool & boundary-work reconstruction (when cycles + extents available)
            h_idx = self.pool_roles.proton_pool
            b_idx = self.pool_roles.buffer_pool
            f_idx = self.pool_roles.field_pool
            pools_err: float | None = None
            cell_work_err: float | None = None
            net_work_err: float | None = None

            if extents_arr is not None and cycles_arr is not None:
                s_ports = self.stoichiometry_ports()
                port_delta_mM = 0.001 * (extents_arr @ s_ports.T)
                pool_from_ports = np.zeros((B, self.n_pools), dtype=np.float64)
                for j in range(self.n_ports):
                    if int(self.port_external[j]) == 0:
                        pool_from_ports[:, int(self.port_map[j])] += port_delta_mM[:, j]
                recon_delta = (
                    seed_delta_mat + cycles_arr @ self.inside_nu + pool_from_ports
                )
                proton_xch = required_cols["leak_mM"] + required_cols["shaft_mM"]
                recon_delta[:, h_idx] += proton_xch
                pools_err = float(np.max(np.abs(final_delta_arr - recon_delta)))

                boundary_mM = -(cycles_arr @ self.outside_nu)
                boundary_mM[:, h_idx] += proton_xch
                mu_eff = self.mu_out.copy()
                mu_eff[f_idx] = self.mu_out[f_idx] - math.log(1000.0 * float(self.outside[f_idx]))
                recon_body_bath = (
                    boundary_mM @ mu_eff + required_cols["reference_log_substrate"]
                ) * cap.gibbs_scale
                cell_work_err = float(
                    np.max(np.abs(required_cols["bath_pJ"] - recon_body_bath))
                )

                recon_mol_bath = np.zeros(B, dtype=np.float64)
                for j in range(self.n_ports):
                    if int(self.port_external[j]) == 0:
                        continue
                    pm = int(self.port_map[j])
                    mu_p = float(self.signal_mu[self.n_internal + j])
                    if pm == f_idx:
                        recon_mol_bath += (
                            -port_delta_mM[:, j] * mu_p
                            + required_cols["molecular_log_substrate"]
                        ) * cap.gibbs_scale
                    else:
                        recon_mol_bath += (
                            -port_delta_mM[:, j]
                            * (mu_p + math.log(1000.0 * float(self.outside[pm])))
                            * cap.gibbs_scale
                        )
                net_work_err = float(
                    np.max(np.abs(required_cols["additional_bath_pJ"] - recon_mol_bath))
                )
                bath = recon_body_bath + recon_mol_bath
            else:
                unmeasured.extend(("pools_mM", "cell_work_pJ", "network_work_pJ"))
                bath = required_cols["bath_pJ"] + required_cols["additional_bath_pJ"]

        # 5. World free-energy closure: dG_fuel + dG_signal + heat + shaft_work - bath = 0
        x_phys_ok = bool(
            np.all(np.isfinite(final_x_arr))
            and np.all(np.where(ring_mask[None, :], final_x_arr >= 0.0, final_x_arr > 0.0))
        )
        mu_sig = self.signal_mu[: self.n_internal]

        def _cont_gibbs_row(y_vec: np.ndarray) -> float:
            with np.errstate(divide="ignore", invalid="ignore"):
                safe_y = np.where(y_vec > 0.0, y_vec, 1.0)
                terms = np.where(y_vec > 0.0, y_vec * (mu_sig + np.log(safe_y) - 1.0), 0.0)
                return 0.001 * cap.gibbs_scale * float(np.sum(terms))

        def _cont_gibbs_batch(y_mat: np.ndarray) -> np.ndarray:
            with np.errstate(divide="ignore", invalid="ignore"):
                safe_y = np.where(y_mat > 0.0, y_mat, 1.0)
                terms = np.where(
                    y_mat > 0.0, y_mat * (mu_sig[None, :] + np.log(safe_y) - 1.0), 0.0
                )
                return 0.001 * cap.gibbs_scale * np.sum(terms, axis=1)

        is_evolving_jump = (
            self.discrete_jumps is not None and self.discrete_jumps.remainder_mode == "evolving"
        )
        has_coop_ring_jumps = (
            self.discrete_jumps is not None
            and self.discrete_jumps.ring_binding_jumps is not None
            and self.switch_rings is not None
            and self.signal_roles.ring_first >= 0
        )
        ring_sp_idx: np.ndarray | None = None
        z_seed_ring: np.ndarray | None = None
        z_fin_ring: np.ndarray | None = None
        ring_copy_err: int | None = None
        g_ring_seed_arr: np.ndarray | None = None
        g_ring_final_arr: np.ndarray | None = None
        if has_coop_ring_jumps:
            assert self.discrete_jumps is not None and self.switch_rings is not None
            dj_ring = self.discrete_jumps
            sw_ring = self.switch_rings
            r0_ring = int(self.signal_roles.ring_first)
            ns_ring = int(self.n_shafts)
            cap_ring = int(sw_ring.max_ring_sites)
            q_ring = float(dj_ring.molecule_quantum_uM)
            ring_sp_idx = np.arange(r0_ring, r0_ring + 3 * ns_ring, dtype=np.intp)
            seed_x_b_ring = np.broadcast_to(seed_x_mat, (B, self.n_internal))
            seed_ring_x = seed_x_b_ring[:, ring_sp_idx]
            fin_ring_x = final_x_arr[:, ring_sp_idx]
            ring_rem_tol = min(float(stoich_tol_uM), 1.0e-9 * q_ring)

            z_seed_ring = np.rint(seed_ring_x / q_ring).astype(np.int64)
            seed_ring_rem_err = float(
                np.max(np.abs(seed_ring_x - z_seed_ring.astype(np.float64) * q_ring))
            )
            seed_trip_sum = z_seed_ring.reshape(B, ns_ring, 3).sum(axis=2)
            if (
                bool(np.any(z_seed_ring < 0))
                or not (math.isfinite(seed_ring_rem_err) and seed_ring_rem_err <= ring_rem_tol)
                or bool(np.any(seed_trip_sum != cap_ring))
            ):
                raise ValueError(
                    "seed_x on cooperative ring species slots must be exact non-negative integer "
                    f"multiples of quantum={q_ring!r} uM with a+b+k=={cap_ring} per shaft "
                    f"(max_rem_err={seed_ring_rem_err:.3e})"
                )

            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                fin_scaled_ring = fin_ring_x / q_ring
                fin_ring_finite = bool(np.all(np.isfinite(fin_scaled_ring)))
                if fin_ring_finite:
                    z_fin_ring = np.rint(fin_scaled_ring).astype(np.int64)
                    fin_ring_rem_err = float(
                        np.max(np.abs(fin_ring_x - z_fin_ring.astype(np.float64) * q_ring))
                    )
                    fin_trip_sum = z_fin_ring.reshape(B, ns_ring, 3).sum(axis=2)
                    ring_copy_err = int(
                        max(
                            int(np.max(np.abs(fin_trip_sum - seed_trip_sum))),
                            int(np.max(np.abs(fin_trip_sum - cap_ring))),
                        )
                    )
                    if (
                        bool(np.any(z_fin_ring < 0))
                        or bool(np.any(z_fin_ring > cap_ring))
                        or not (
                            math.isfinite(fin_ring_rem_err)
                            and fin_ring_rem_err <= ring_rem_tol
                        )
                        or ring_copy_err != 0
                    ):
                        x_phys_ok = False
                else:
                    x_phys_ok = False
                    z_fin_ring = np.zeros_like(z_seed_ring)
                    ring_copy_err = 1

            chem_scale_ring = 0.001 * cap.gibbs_scale
            ln_q_ring = math.log(q_ring)
            mu_ring = mu_sig[ring_sp_idx]
            lg_ring_lut = np.array(
                [math.lgamma(m + 1) for m in range(cap_ring + 1)], dtype=np.float64
            )
            g_ring_seed_arr = chem_scale_ring * q_ring * np.sum(
                z_seed_ring.astype(np.float64) * (mu_ring[None, :] + ln_q_ring)
                + lg_ring_lut[z_seed_ring],
                axis=1,
            )
            if (
                x_phys_ok
                and z_fin_ring is not None
                and bool(np.all((z_fin_ring >= 0) & (z_fin_ring <= cap_ring)))
            ):
                g_ring_final_arr = chem_scale_ring * q_ring * np.sum(
                    z_fin_ring.astype(np.float64) * (mu_ring[None, :] + ln_q_ring)
                    + lg_ring_lut[z_fin_ring],
                    axis=1,
                )
            else:
                g_ring_final_arr = np.full(B, math.nan, dtype=np.float64)
        if final_jump_copies is not None and self.discrete_jumps is None:
            raise ValueError(
                "final_jump_copies was provided, but this FusedGraphIR has discrete_jumps=None"
            )
        if seed_jump_copies is not None and self.discrete_jumps is None:
            raise ValueError(
                "seed_jump_copies was provided, but this FusedGraphIR has discrete_jumps=None"
            )

        _JUMP_COPY_INT32_MAX = (1 << 31) - 1

        def _parse_jump_copies(
            raw: Any,
            expected_shape: tuple[int, ...],
            label: str,
            *,
            raise_on_range: bool,
        ) -> tuple[np.ndarray, bool]:
            if not isinstance(raw, np.ndarray):
                def _check_seq_strict_int(obj: Any) -> None:
                    if isinstance(obj, np.ndarray):
                        if obj.dtype == np.dtype(object):
                            for elem in obj.flat:
                                _check_seq_strict_int(elem)
                        elif obj.dtype == np.bool_ or not np.issubdtype(obj.dtype, np.integer):
                            raise ValueError(
                                f"{label} must have an integer dtype, got {obj.dtype}"
                            )
                    elif isinstance(obj, (list, tuple)):
                        for item in obj:
                            _check_seq_strict_int(item)
                    elif isinstance(obj, (bool, np.bool_)) or not isinstance(
                        obj, (int, np.integer)
                    ):
                        raise ValueError(
                            f"{label} must contain strict integers (rejecting bool/float/object), "
                            f"got {obj!r}"
                        )

                _check_seq_strict_int(raw)
            arr = np.asarray(raw)
            if arr.dtype == np.dtype(object):
                if arr.ndim != len(expected_shape) or arr.shape != expected_shape:
                    raise ValueError(
                        f"{label} shape {arr.shape} != expected {expected_shape}"
                    )
                vals: list[int] = []
                in_range = True
                for elem in arr.flat:
                    if isinstance(elem, (bool, np.bool_)) or not isinstance(
                        elem, (int, np.integer)
                    ):
                        raise ValueError(
                            f"{label} must contain strict integers (rejecting bool/float/object), "
                            f"got {elem!r}"
                        )
                    iv = int(elem)
                    if iv < 0 or iv > _JUMP_COPY_INT32_MAX:
                        in_range = False
                        if raise_on_range:
                            raise ValueError(
                                f"{label} values must lie in supported int32 non-negative "
                                f"range [0, {_JUMP_COPY_INT32_MAX}], got {iv}"
                            )
                    vals.append(iv)
                if in_range:
                    return np.array(vals, dtype=np.int64).reshape(expected_shape), True
                return arr, False

            if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
                raise ValueError(f"{label} must have an integer dtype, got {arr.dtype}")
            if arr.ndim != len(expected_shape) or arr.shape != expected_shape:
                raise ValueError(f"{label} shape {arr.shape} != expected {expected_shape}")

            if arr.size == 0:
                in_range = True
            elif np.issubdtype(arr.dtype, np.unsignedinteger):
                in_range = not bool(np.any(arr > np.uint64(_JUMP_COPY_INT32_MAX)))
            else:
                in_range = not bool(
                    np.any(arr < 0) or np.any(arr > _JUMP_COPY_INT32_MAX)
                )
            if not in_range:
                if raise_on_range:
                    raise ValueError(
                        f"{label} values must lie in supported int32 non-negative "
                        f"range [0, {_JUMP_COPY_INT32_MAX}]"
                    )
                return arr, False
            return arr.astype(np.int64, copy=False), True

        jump_copy_err: int | None = None
        init_cp_arr: np.ndarray | None = None
        if self.discrete_jumps is not None:
            dj_chk = self.discrete_jumps
            if seed_jump_copies is not None:
                raw_sc_ndim = np.asarray(seed_jump_copies).ndim
                exp_sc_shape = (
                    (B, dj_chk.n_jump_species)
                    if raw_sc_ndim == 2
                    else (dj_chk.n_jump_species,)
                )
                init_cp_arr, _ = _parse_jump_copies(
                    seed_jump_copies,
                    exp_sc_shape,
                    "seed_jump_copies",
                    raise_on_range=True,
                )
            else:
                init_cp_arr, _ = _parse_jump_copies(
                    dj_chk.initial_copies,
                    (dj_chk.n_jump_species,),
                    "discrete_jumps.initial_copies",
                    raise_on_range=True,
                )

        def _check_jump_copy_conservation(
            dj_spec: DiscreteJumpSpec,
            seed_cp: np.ndarray,
            final_cp: np.ndarray,
            *,
            cp_in_range: bool = True,
        ) -> int:
            seed_cp_2d = seed_cp[None, :] if seed_cp.ndim == 1 else seed_cp
            comps = dj_spec.connected_components()
            max_err = 0
            for comp in comps:
                if cp_in_range and len(comp) <= (1 << 31):
                    c_idx = np.asarray(comp, dtype=np.intp)
                    seed_sums = np.sum(seed_cp_2d[:, c_idx], axis=1, dtype=np.int64)
                    final_sums = np.sum(final_cp[:, c_idx], axis=1, dtype=np.int64)
                    comp_err = int(np.max(np.abs(final_sums - seed_sums)))
                else:
                    # Exact arbitrary-precision Python int summation prevents int64 wraparound
                    comp_err = 0
                    for row_i in range(int(final_cp.shape[0])):
                        s_row = 0 if seed_cp_2d.shape[0] == 1 else row_i
                        seed_sum_py = sum(int(seed_cp_2d[s_row, idx]) for idx in comp)
                        row_sum_py = sum(int(final_cp[row_i, idx]) for idx in comp)
                        diff_py = abs(row_sum_py - seed_sum_py)
                        if diff_py > comp_err:
                            comp_err = diff_py
                if comp_err > max_err:
                    max_err = comp_err
            return max_err

        if is_evolving_jump:
            assert self.discrete_jumps is not None and init_cp_arr is not None
            dj = self.discrete_jumps
            if final_jump_copies is None:
                unmeasured.extend(("separable_jump_free_energy_pJ", "jump_copy_conservation"))
                if (
                    ring_sp_idx is not None
                    and g_ring_seed_arr is not None
                    and g_ring_final_arr is not None
                ):
                    sx_zero = np.broadcast_to(seed_x_mat, (B, self.n_internal)).copy()
                    fx_zero = final_x_arr.copy()
                    sx_zero[:, ring_sp_idx] = 0.0
                    fx_zero[:, ring_sp_idx] = 0.0
                    g_sig_seed: float | np.ndarray = g_ring_seed_arr + _cont_gibbs_batch(sx_zero)
                    g_sig_final = g_ring_final_arr + _cont_gibbs_batch(fx_zero)
                else:
                    g_sig_seed = (
                        _cont_gibbs_row(seed_x_arr)
                        if seed_x_arr.ndim == 1
                        else _cont_gibbs_batch(seed_x_arr)
                    )
                    g_sig_final = _cont_gibbs_batch(final_x_arr)
            else:
                cp_arr, cp_in_range = _parse_jump_copies(
                    final_jump_copies,
                    (B, dj.n_jump_species),
                    "final_jump_copies",
                    raise_on_range=False,
                )
                if not cp_in_range:
                    x_phys_ok = False
                jump_copy_err = _check_jump_copy_conservation(
                    dj, init_cp_arr, cp_arr, cp_in_range=cp_in_range
                )
                if ring_copy_err is not None:
                    jump_copy_err = max(jump_copy_err, ring_copy_err)
                q_uM = float(dj.molecule_quantum_uM)
                ln_q = math.log(q_uM)
                sp_idx = dj.species_indices.astype(np.intp, copy=False)
                chem_scale = 0.001 * cap.gibbs_scale
                mu_sp = mu_sig[sp_idx]

                if seed_x_arr.ndim == 1 and init_cp_arr.ndim == 1:
                    init_cp = init_cp_arr
                    seed_y = seed_x_arr.copy()
                    seed_y[sp_idx] = seed_y[sp_idx] - init_cp.astype(np.float64) * q_uM
                    if not (
                        np.all(np.isfinite(seed_y))
                        and np.all(
                            np.where(ring_mask[sp_idx], seed_y[sp_idx] >= 0.0, seed_y[sp_idx] > 0.0)
                        )
                    ):
                        raise ValueError(
                            "seed_x - discrete_jumps.initial_copies * quantum must be strictly "
                            "positive on all discrete jump species"
                        )
                    g_disc_seed = chem_scale * q_uM * float(
                        sum(
                            int(init_cp[s]) * (float(mu_sp[s]) + ln_q)
                            + math.lgamma(int(init_cp[s]) + 1)
                            for s in range(dj.n_jump_species)
                        )
                    )
                    if ring_sp_idx is not None and g_ring_seed_arr is not None:
                        seed_y[ring_sp_idx] = 0.0
                        g_sig_seed = g_disc_seed + g_ring_seed_arr + _cont_gibbs_row(seed_y)
                    else:
                        g_sig_seed = g_disc_seed + _cont_gibbs_row(seed_y)
                else:
                    seed_x_b = np.broadcast_to(seed_x_mat, (B, self.n_internal))
                    init_cp_2d = (
                        init_cp_arr[None, :] if init_cp_arr.ndim == 1 else init_cp_arr
                    )
                    init_cp_b = np.broadcast_to(init_cp_2d, (B, dj.n_jump_species))
                    seed_y_mat = np.array(seed_x_b, dtype=np.float64, copy=True)
                    seed_y_mat[:, sp_idx] = (
                        seed_y_mat[:, sp_idx] - init_cp_b.astype(np.float64) * q_uM
                    )
                    if not (
                        np.all(np.isfinite(seed_y_mat))
                        and np.all(
                            np.where(
                                ring_mask[sp_idx][None, :],
                                seed_y_mat[:, sp_idx] >= 0.0,
                                seed_y_mat[:, sp_idx] > 0.0,
                            )
                        )
                    ):
                        raise ValueError(
                            "seed_x - seed_jump_copies * quantum must be strictly "
                            "positive on all discrete jump species"
                        )
                    max_zs = int(np.max(init_cp_b)) if init_cp_b.size > 0 else 0
                    if max_zs <= 100_000:
                        lg_lut_s = np.array(
                            [math.lgamma(k + 1) for k in range(max_zs + 1)], dtype=np.float64
                        )
                        lg_mat_s = lg_lut_s[init_cp_b]
                    else:
                        lg_mat_s = np.array(
                            [math.lgamma(int(v) + 1) for v in init_cp_b.ravel()], dtype=np.float64
                        ).reshape(init_cp_b.shape)
                    g_disc_seed_b = chem_scale * q_uM * np.sum(
                        init_cp_b.astype(np.float64) * (mu_sp[None, :] + ln_q) + lg_mat_s, axis=1
                    )
                    if ring_sp_idx is not None and g_ring_seed_arr is not None:
                        seed_y_mat[:, ring_sp_idx] = 0.0
                        g_sig_seed = g_disc_seed_b + g_ring_seed_arr + _cont_gibbs_batch(seed_y_mat)
                    else:
                        g_sig_seed = g_disc_seed_b + _cont_gibbs_batch(seed_y_mat)

                if cp_in_range:
                    cp_f64 = cp_arr.astype(np.float64)
                    final_y = final_x_arr.copy()
                    final_y[:, sp_idx] = final_y[:, sp_idx] - cp_f64 * q_uM
                    if not (
                        np.all(np.isfinite(final_y))
                        and np.all(np.where(ring_mask[None, :], final_y >= 0.0, final_y > 0.0))
                        and np.all(cp_f64 * q_uM <= final_x_arr[:, sp_idx])
                    ):
                        x_phys_ok = False
                else:
                    final_y = np.full_like(final_x_arr, math.nan)

                if x_phys_ok:
                    max_z = int(np.max(cp_arr)) if cp_arr.size > 0 else 0
                    if max_z <= 100_000:
                        lg_lut = np.array(
                            [math.lgamma(k + 1) for k in range(max_z + 1)], dtype=np.float64
                        )
                        lg_mat = lg_lut[cp_arr]
                    else:
                        lg_mat = np.array(
                            [math.lgamma(int(v) + 1) for v in cp_arr.ravel()], dtype=np.float64
                        ).reshape(cp_arr.shape)
                    g_disc_final = chem_scale * q_uM * np.sum(
                        cp_arr.astype(np.float64) * (mu_sp[None, :] + ln_q) + lg_mat, axis=1
                    )
                    if ring_sp_idx is not None and g_ring_final_arr is not None:
                        final_y[:, ring_sp_idx] = 0.0
                        g_sig_final = g_disc_final + g_ring_final_arr + _cont_gibbs_batch(final_y)
                    else:
                        g_sig_final = g_disc_final + _cont_gibbs_batch(final_y)
                else:
                    g_sig_final = np.full(B, math.nan, dtype=np.float64)
        else:
            if final_jump_copies is not None:
                assert self.discrete_jumps is not None and init_cp_arr is not None
                dj = self.discrete_jumps
                cp_arr, cp_in_range = _parse_jump_copies(
                    final_jump_copies,
                    (B, dj.n_jump_species),
                    "final_jump_copies",
                    raise_on_range=False,
                )
                if not cp_in_range:
                    x_phys_ok = False
                jump_copy_err = _check_jump_copy_conservation(
                    dj, init_cp_arr, cp_arr, cp_in_range=cp_in_range
                )
                if ring_copy_err is not None:
                    jump_copy_err = max(jump_copy_err, ring_copy_err)
                q_uM = float(dj.molecule_quantum_uM)
                sp_idx = dj.species_indices.astype(np.intp, copy=False)
                init_cp_2d = init_cp_arr[None, :] if init_cp_arr.ndim == 1 else init_cp_arr
                seed_rem = seed_x_mat[:, sp_idx] - init_cp_2d.astype(np.float64) * q_uM
                if not (
                    np.all(np.isfinite(seed_rem))
                    and np.all(
                        np.where(ring_mask[sp_idx][None, :], seed_rem >= 0.0, seed_rem > 0.0)
                    )
                ):
                    raise ValueError(
                        "seed_x - discrete_jumps.initial_copies * quantum must be strictly "
                        "positive on all discrete jump species"
                    )
                if cp_in_range:
                    cp_f64 = cp_arr.astype(np.float64)
                    final_y_sp = final_x_arr[:, sp_idx] - cp_f64 * q_uM
                    if not (
                        np.all(np.isfinite(final_y_sp))
                        and np.all(
                            np.where(
                                ring_mask[sp_idx][None, :],
                                final_y_sp >= 0.0,
                                final_y_sp > 0.0,
                            )
                        )
                        and np.all(cp_f64 * q_uM <= final_x_arr[:, sp_idx])
                    ):
                        x_phys_ok = False
                    delta_n = cp_arr - init_cp_2d
                    delta_x = final_x_arr[:, sp_idx] - seed_x_mat[:, sp_idx]
                    frozen_site_err = (
                        float(np.max(np.abs(delta_x - delta_n.astype(np.float64) * q_uM)))
                        if sp_idx.size > 0
                        else 0.0
                    )
                    frozen_site_tol = min(float(stoich_tol_uM), 0.25 * q_uM)
                    if not (
                        math.isfinite(frozen_site_err)
                        and math.isfinite(frozen_site_tol)
                        and frozen_site_err < frozen_site_tol
                    ):
                        x_phys_ok = False
            elif self.discrete_jumps is not None:
                unmeasured.append("jump_copy_conservation")
                if ring_copy_err is not None:
                    jump_copy_err = ring_copy_err
            if (
                ring_sp_idx is not None
                and g_ring_seed_arr is not None
                and g_ring_final_arr is not None
            ):
                sx_zero = np.broadcast_to(seed_x_mat, (B, self.n_internal)).copy()
                fx_zero = final_x_arr.copy()
                sx_zero[:, ring_sp_idx] = 0.0
                fx_zero[:, ring_sp_idx] = 0.0
                g_sig_seed = g_ring_seed_arr + _cont_gibbs_batch(sx_zero)
                g_sig_final = g_ring_final_arr + _cont_gibbs_batch(fx_zero)
            else:
                g_sig_seed = (
                    _cont_gibbs_row(seed_x_arr)
                    if seed_x_arr.ndim == 1
                    else _cont_gibbs_batch(seed_x_arr)
                )
                g_sig_final = _cont_gibbs_batch(final_x_arr)

        ref = self.gibbs_ref
        mu_fuel = self.gibbs_mu
        unbuf_cols = np.array(
            [i for i in range(self.n_pools) if i != h_idx and i != b_idx],
            dtype=np.intp,
        )
        unbuf_init_minus_ref = self.model_initial[unbuf_cols] - ref[unbuf_cols]

        def fuel_gibbs_batch(d_mat: np.ndarray, x_mat: np.ndarray) -> tuple[np.ndarray, bool]:
            tot = self.model_initial[None, :] + d_mat
            h_tot = tot[:, h_idx]
            den = cap.kd + cap.buffer_total - h_tot
            with np.errstate(divide="ignore", invalid="ignore"):
                h_free = 2.0 * cap.kd * h_tot / (den + np.sqrt(den * den + 4.0 * cap.kd * h_tot))
                bound = h_tot - h_free
                free_mat = tot.copy()
                free_mat[:, h_idx] = h_free
                free_mat[:, b_idx] -= bound
                phys_ok = bool(
                    np.all(np.isfinite(d_mat))
                    and np.all(np.isfinite(tot))
                    and np.all(tot > 0.0)
                    and np.all(np.isfinite(free_mat))
                    and np.all(free_mat > 0.0)
                    and np.all(np.isfinite(bound))
                    and np.all(bound >= 0.0)
                )
                n_all = np.concatenate([free_mat, bound[:, None]], axis=1)
                # Avoid catastrophic (ref + d) - ref and log(ref + d) - log(ref) cancellation on
                # large-concentration pools (e.g. 55 M water solvent) when |d| << ref.
                d = n_all - ref[None, :]
                if unbuf_cols.size > 0:
                    d[:, unbuf_cols] = unbuf_init_minus_ref[None, :] + d_mat[:, unbuf_cols]
                u = d / ref[None, :]
                valid_log = (n_all > 0.0) & (ref[None, :] > 0.0) & (u > -1.0)
                safe_u = np.where(valid_log, u, 0.0)
                log1p_u = np.log1p(safe_u)
                t_nl = np.where(
                    np.abs(safe_u) < 1.0e-3,
                    -safe_u
                    * safe_u
                    * (
                        0.5
                        - safe_u
                        * ((1.0 / 3.0) - safe_u * (0.25 - safe_u * (0.2 - safe_u / 6.0)))
                    ),
                    log1p_u - safe_u,
                )
                ent = np.where(valid_log, d * log1p_u + ref[None, :] * t_nl, -d)
                g_chem = cap.gibbs_scale * np.sum(d * mu_fuel[None, :] + ent, axis=1)
                q_s = 0.001 * ((x_mat - self.signal0[None, :]) @ self.signal_z)
                v_now = cap.v0 + cap.voltage_scale * (d_mat @ self.pool_valence + q_s)
                g_tot = g_chem + 0.5 * cap.capacitance * 1e12 * (v_now - cap.v0) * (v_now + cap.v0)
            return g_tot, phys_ok

        dG_sig = g_sig_final - g_sig_seed

        if seed_delta_arr.ndim == 1 and seed_x_arr.ndim == 1:
            g_fuel_seed_arr, seed_phys_ok = fuel_gibbs_batch(
                seed_delta_arr[None, :], seed_x_arr[None, :]
            )
            g_fuel_seed: float | np.ndarray = g_fuel_seed_arr[0]
        else:
            g_fuel_seed, seed_phys_ok = fuel_gibbs_batch(
                np.broadcast_to(seed_delta_mat, (B, self.n_pools)),
                np.broadcast_to(seed_x_mat, (B, self.n_internal)),
            )
        g_fuel_final, delta_phys_ok = fuel_gibbs_batch(final_delta_arr, final_x_arr)
        dG_fuel = g_fuel_final - g_fuel_seed

        heat = required_cols["body_heat_pJ"] + required_cols["reaction_heat_pJ"]
        work = required_cols["shaft_work_pJ"]

        # 5a. Hook D reversible mark-switch heat & conformational free-energy closure
        # Never substitute zeros for missing partner arrays; in mode="study", both
        # switch_heat_pJ and switch_dG_pJ are required whenever self.switch_rings is enabled.
        ns_aud = int(self.n_shafts)

        def _parse_state_bits(raw_st: Any, label_st: str, *, allow_1d: bool) -> np.ndarray:
            if not isinstance(raw_st, np.ndarray):
                def _chk_bit_seq(obj: Any) -> None:
                    if isinstance(obj, np.ndarray):
                        if obj.dtype == np.bool_ or not np.issubdtype(
                            obj.dtype, np.integer
                        ):
                            raise ValueError(
                                f"{label_st} must have integer dtype (values in {{0, 1}})"
                            )
                    elif isinstance(obj, (list, tuple)):
                        for itm in obj:
                            _chk_bit_seq(itm)
                    elif isinstance(obj, (bool, np.bool_)) or not isinstance(
                        obj, (int, np.integer)
                    ):
                        raise ValueError(
                            f"{label_st} must contain strict integers in {{0, 1}}, "
                            f"got {obj!r}"
                        )

                _chk_bit_seq(raw_st)
            arr_st = np.asarray(raw_st)
            if arr_st.dtype == np.bool_ or not np.issubdtype(arr_st.dtype, np.integer):
                raise ValueError(
                    f"{label_st} must have an integer dtype (values in {{0, 1}}), "
                    f"got {arr_st.dtype}"
                )
            valid_shapes = ((ns_aud,), (B, ns_aud)) if allow_1d else ((B, ns_aud),)
            if arr_st.shape not in valid_shapes:
                raise ValueError(
                    f"{label_st} shape {arr_st.shape} != expected {valid_shapes}"
                )
            out_st = arr_st.astype(np.int64, copy=False)
            if bool(np.any((out_st != 0) & (out_st != 1))):
                raise ValueError(f"{label_st} entries must be in {{0, 1}}")
            if out_st.ndim == 1:
                return np.broadcast_to(out_st[None, :], (B, ns_aud))
            return out_st

        fin_motor_mat = (
            _parse_state_bits(final_motor_states, "final_motor_states", allow_1d=False)
            if final_motor_states is not None
            else None
        )
        fin_native_mat = (
            _parse_state_bits(
                final_native_ring_states, "final_native_ring_states", allow_1d=False
            )
            if final_native_ring_states is not None
            else None
        )
        if (
            fin_motor_mat is not None
            and fin_native_mat is not None
            and not bool(np.array_equal(fin_motor_mat, fin_native_mat))
        ):
            raise ValueError(
                "final_motor_states disagrees with final_native_ring_states in audit_batch"
            )
        eff_final_motor: np.ndarray | None = (
            fin_native_mat if fin_motor_mat is None else fin_motor_mat
        )
        has_imposed_dir_pol = (
            pol_arr_aud is not None
            and bool(np.any(pol_arr_aud == int(PolicyMode.IMPOSED_DIRECTION_TAPE)))
        )
        disallow_view_motor_fallback = (
            decoupled_native_opt is True
            or (has_imposed_dir_pol and decoupled_native_opt is not False)
        )

        switch_work_err: float | None = None
        switch_phys_ok = True
        if switch_heat_pJ is not None and switch_dG_pJ is not None:
            sw_heat_arr = np.asarray(switch_heat_pJ, dtype=np.float64)
            if sw_heat_arr.ndim != 1 or sw_heat_arr.shape != (B,):
                raise ValueError(
                    f"switch_heat_pJ shape {sw_heat_arr.shape} != expected ({B},)"
                )
            sw_dG_arr = np.asarray(switch_dG_pJ, dtype=np.float64)
            if sw_dG_arr.ndim != 1 or sw_dG_arr.shape != (B,):
                raise ValueError(
                    f"switch_dG_pJ shape {sw_dG_arr.shape} != expected ({B},)"
                )
            switch_phys_ok = bool(
                np.all(np.isfinite(sw_heat_arr)) and np.all(np.isfinite(sw_dG_arr))
            )
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                switch_work_err = float(np.max(np.abs(sw_dG_arr + sw_heat_arr)))
                world_err = float(
                    np.max(
                        np.abs(dG_fuel + dG_sig + sw_dG_arr + heat + sw_heat_arr + work - bath)
                    )
                )
            if has_coop_ring_jumps:
                assert self.switch_rings is not None
                sw_r_aud = self.switch_rings
                cap_aud = int(sw_r_aud.max_ring_sites)
                couple_dir_cfg = bool(sw_r_aud.refresh_couple_direction_log)
                is_conf_mode = sw_r_aud.switch_table_mode == "conformational"
                if pol_arr_aud is not None:
                    is_ring_pol_mask = (
                        (pol_arr_aud == int(PolicyMode.REVERSIBLE_MARK_SWITCH))
                        | (pol_arr_aud == int(PolicyMode.IMPOSED_DIRECTION_TAPE))
                    )
                    if use_direction_log is not None:
                        if bool(use_direction_log) and not bool(np.all(is_ring_pol_mask)):
                            raise ValueError(
                                "use_direction_log=True contradicts non-ring policies in "
                                "audit_batch"
                            )
                        if (not bool(use_direction_log)) and bool(np.any(is_ring_pol_mask)):
                            raise ValueError(
                                "use_direction_log=False contradicts reversible ring policies in "
                                "audit_batch (reversible direction switches always book "
                                "switch_log_table heat)"
                            )
                elif use_direction_log is not None:
                    is_ring_pol_mask = np.full(B, bool(use_direction_log), dtype=bool)
                else:
                    is_ring_pol_mask = np.ones(B, dtype=bool)

                any_ring_pol = bool(np.any(is_ring_pol_mask))
                if couple_dir_cfg and not is_conf_mode:
                    if use_direction_log is True or any_ring_pol:
                        raise ValueError(
                            "CooperativeRingJumpSpec with refresh_couple_direction_log=True "
                            "and switch_table_mode='direction' does not define a state potential"
                        )
                uncoupled_dL_per_shaft: np.ndarray | None = None
                if not couple_dir_cfg:
                    uncoupled_dL_per_shaft, dl_aud_errs = extract_uncoupled_coop_direction_dL(
                        sw_r_aud
                    )
                    if dl_aud_errs:
                        raise ValueError(
                            "audit_batch refused CooperativeRingJumpSpec with non-conservative "
                            f"uncoupled switch_log_table: {dl_aud_errs[0]}"
                        )

                if final_ring_states is None:
                    unmeasured.append("cooperative_ring_potential_pJ")
                    if disallow_view_motor_fallback and eff_final_motor is None:
                        switch_phys_ok = False
                else:
                    s_fin_mat = _parse_state_bits(
                        final_ring_states, "final_ring_states", allow_1d=False
                    )
                    s_seed_mat = (
                        _parse_state_bits(initial_ring_states, "initial_ring_states", allow_1d=True)
                        if initial_ring_states is not None
                        else np.broadcast_to(
                            np.asarray(sw_r_aud.initial_ring_states, dtype=np.int64)[None, :],
                            (B, ns_aud),
                        )
                    )
                    d_seed_mat = (
                        _parse_state_bits(
                            initial_motor_states, "initial_motor_states", allow_1d=True
                        )
                        if initial_motor_states is not None
                        else s_seed_mat
                    )
                    d_fin_mat: np.ndarray | None = None
                    if eff_final_motor is not None:
                        d_fin_mat = eff_final_motor
                    elif not any_ring_pol:
                        d_fin_mat = np.zeros((B, ns_aud), dtype=np.int64)
                    elif disallow_view_motor_fallback:
                        unmeasured.append("cooperative_ring_potential_pJ")
                        switch_phys_ok = False
                    elif all(f"motor{j}" in view_row for j in range(ns_aud)):
                        m_cols = np.stack(
                            [_view_col(f"motor{j}") for j in range(ns_aud)], axis=1
                        )
                        if np.all(np.isfinite(m_cols[is_ring_pol_mask])):
                            m_clean = np.where(np.isfinite(m_cols), m_cols, 0.0)
                            d_fin_mat = (np.rint(m_clean) != 0).astype(np.int64)
                        else:
                            switch_phys_ok = False
                    else:
                        unmeasured.append("cooperative_ring_potential_pJ")

                    if d_fin_mat is not None:
                        if (
                            x_phys_ok
                            and z_seed_ring is not None
                            and z_fin_ring is not None
                            and bool(np.all((z_fin_ring >= 0) & (z_fin_ring <= cap_aud)))
                        ):
                            ts_aud = z_seed_ring.reshape(B, ns_aud, 3)
                            tf_aud = z_fin_ring.reshape(B, ns_aud, 3)
                            n0_aud = cap_aud - ts_aud[:, :, 0]
                            k0_aud = ts_aud[:, :, 2]
                            n1_aud = cap_aud - tf_aud[:, :, 0]
                            k1_aud = tf_aud[:, :, 2]
                            rw_aud = sw_r_aud.ring_weight_table
                            sl_aud = sw_r_aud.switch_log_table
                            sh_idx_aud = np.arange(ns_aud, dtype=np.intp)[None, :]
                            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                                dw0_aud = (
                                    rw_aud[sh_idx_aud, n1_aud, s_fin_mat, 0]
                                    - rw_aud[sh_idx_aud, n0_aud, s_seed_mat, 0]
                                )
                                dw1_aud = (
                                    rw_aud[sh_idx_aud, n1_aud, s_fin_mat, 1]
                                    * k1_aud.astype(np.float64)
                                    - rw_aud[sh_idx_aud, n0_aud, s_seed_mat, 1]
                                    * k0_aud.astype(np.float64)
                                )
                                d_ell_aud = dw0_aud + dw1_aud
                                if any_ring_pol:
                                    if couple_dir_cfg:
                                        d_dir_aud = (
                                            sl_aud[sh_idx_aud, n1_aud, s_fin_mat, d_fin_mat]
                                            - sl_aud[sh_idx_aud, n0_aud, s_seed_mat, d_seed_mat]
                                        )
                                    else:
                                        assert uncoupled_dL_per_shaft is not None
                                        d_dir_aud = (
                                            (d_fin_mat - d_seed_mat).astype(np.float64)
                                            * uncoupled_dL_per_shaft[None, :]
                                        )
                                    d_ell_aud = np.where(
                                        is_ring_pol_mask[:, None],
                                        d_ell_aud + d_dir_aud,
                                        d_ell_aud,
                                    )
                                delta_phi_ring = -float(cap.kb_pJ) * np.sum(d_ell_aud, axis=1)
                                phi_ring_err = float(np.max(np.abs(sw_dG_arr - delta_phi_ring)))
                            if not math.isfinite(phi_ring_err):
                                switch_phys_ok = False
                                switch_work_err = math.nan
                            elif math.isfinite(switch_work_err):
                                switch_work_err = max(switch_work_err, phi_ring_err)
                        else:
                            switch_phys_ok = False
                            switch_work_err = math.nan
        elif (switch_heat_pJ is not None) or (switch_dG_pJ is not None):
            # Half-supplied partner pair: never fabricate np.zeros(B) for the missing partner
            if switch_heat_pJ is not None:
                sw_h_chk = np.asarray(switch_heat_pJ, dtype=np.float64)
                if sw_h_chk.ndim != 1 or sw_h_chk.shape != (B,):
                    raise ValueError(
                        f"switch_heat_pJ shape {sw_h_chk.shape} != expected ({B},)"
                    )
                unmeasured.extend(("switch_ring_heat_pJ", "switch_dG_pJ"))
            else:
                sw_g_chk = np.asarray(switch_dG_pJ, dtype=np.float64)
                if sw_g_chk.ndim != 1 or sw_g_chk.shape != (B,):
                    raise ValueError(
                        f"switch_dG_pJ shape {sw_g_chk.shape} != expected ({B},)"
                    )
                unmeasured.extend(("switch_ring_heat_pJ", "switch_heat_pJ"))
            switch_phys_ok = False
            world_err = float(np.max(np.abs(dG_fuel + dG_sig + heat + work - bath)))
        else:
            if self.switch_rings is not None:
                unmeasured.append("switch_ring_heat_pJ")
            if has_coop_ring_jumps and (
                final_ring_states is None
                or (disallow_view_motor_fallback and eff_final_motor is None)
            ):
                unmeasured.append("cooperative_ring_potential_pJ")
            if has_coop_ring_jumps and disallow_view_motor_fallback and eff_final_motor is None:
                switch_phys_ok = False
            world_err = float(np.max(np.abs(dG_fuel + dG_sig + heat + work - bath)))

        # 5b. Independent Hook B mechanical power-closure check (never zero-fill missing partners!)
        mech_work_err: float | None = None
        mech_phys_ok = True
        is_visco_pivot = (
            self.stokes_pivot is not None and float(self.stokes_pivot.viscoelastic_tau_s) > 0.0
        )
        is_rigid_pivot = (
            self.stokes_pivot is not None and float(self.stokes_pivot.viscoelastic_tau_s) == 0.0
        )
        has_explicit_mech = (
            fluid_heat_pJ is not None
            or hinge_heat_pJ is not None
            or elastic_storage_pJ is not None
        )
        fluid_arr: np.ndarray | None = None
        if fluid_heat_pJ is not None:
            fluid_arr = np.asarray(fluid_heat_pJ, dtype=np.float64)
            if fluid_arr.ndim != 1 or fluid_arr.shape != (B,):
                raise ValueError(
                    f"fluid_heat_pJ shape {fluid_arr.shape} != expected ({B},)"
                )
        elif "fluid_heat_pJ" in view_row:
            fluid_arr = _view_col("fluid_heat_pJ")

        if is_visco_pivot:
            if (
                fluid_arr is not None
                and hinge_heat_pJ is not None
                and elastic_storage_pJ is not None
            ):
                hinge_arr = np.asarray(hinge_heat_pJ, dtype=np.float64)
                if hinge_arr.ndim != 1 or hinge_arr.shape != (B,):
                    raise ValueError(
                        f"hinge_heat_pJ shape {hinge_arr.shape} != expected ({B},)"
                    )
                el_arr = np.asarray(elastic_storage_pJ, dtype=np.float64)
                if el_arr.ndim != 1 or el_arr.shape != (B,):
                    raise ValueError(
                        f"elastic_storage_pJ shape {el_arr.shape} != expected ({B},)"
                    )
                if np.ndim(seed_elastic_storage_pJ) == 0:
                    seed_el_arr = np.full(B, float(seed_elastic_storage_pJ), dtype=np.float64)
                else:
                    seed_el_arr = np.asarray(seed_elastic_storage_pJ, dtype=np.float64)
                    if seed_el_arr.ndim != 1 or seed_el_arr.shape != (B,):
                        raise ValueError(
                            f"seed_elastic_storage_pJ shape {seed_el_arr.shape} != expected ({B},)"
                        )
                mech_phys_ok = bool(
                    np.all(np.isfinite(fluid_arr))
                    and np.all(np.isfinite(hinge_arr))
                    and np.all(np.isfinite(el_arr))
                    and np.all(np.isfinite(seed_el_arr))
                    and np.all(fluid_arr >= -1.0e-13)
                    and np.all(hinge_arr >= -1.0e-13)
                    and np.all(el_arr >= -1.0e-13)
                    and np.all(seed_el_arr >= -1.0e-13)
                )
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    d_el = el_arr - seed_el_arr
                    mech_work_err = float(np.max(np.abs(work - (fluid_arr + hinge_arr + d_el))))
            else:
                unmeasured.append("mechanical_work_pJ")
                if fluid_arr is None:
                    unmeasured.append("fluid_heat_pJ")
                if hinge_heat_pJ is None:
                    unmeasured.append("hinge_heat_pJ")
                if elastic_storage_pJ is None:
                    unmeasured.append("elastic_storage_pJ")
                if has_explicit_mech:
                    # Partial viscoelastic partner supplied: never substitute zeros
                    mech_phys_ok = False
        elif is_rigid_pivot or has_explicit_mech:
            partial_visco_pair = (hinge_heat_pJ is not None) != (elastic_storage_pJ is not None)
            if fluid_arr is None or partial_visco_pair:
                unmeasured.append("mechanical_work_pJ")
                if fluid_arr is None:
                    unmeasured.append("fluid_heat_pJ")
                if hinge_heat_pJ is None and elastic_storage_pJ is not None:
                    unmeasured.append("hinge_heat_pJ")
                if elastic_storage_pJ is None and hinge_heat_pJ is not None:
                    unmeasured.append("elastic_storage_pJ")
                if partial_visco_pair or has_explicit_mech:
                    mech_phys_ok = False
            else:
                if hinge_heat_pJ is not None and elastic_storage_pJ is not None:
                    hinge_arr = np.asarray(hinge_heat_pJ, dtype=np.float64)
                    if hinge_arr.ndim != 1 or hinge_arr.shape != (B,):
                        raise ValueError(
                            f"hinge_heat_pJ shape {hinge_arr.shape} != expected ({B},)"
                        )
                    el_arr = np.asarray(elastic_storage_pJ, dtype=np.float64)
                    if el_arr.ndim != 1 or el_arr.shape != (B,):
                        raise ValueError(
                            f"elastic_storage_pJ shape {el_arr.shape} != expected ({B},)"
                        )
                else:
                    # Rigid Hook B (viscoelastic_tau_s == 0): hinge dissipation & storage are 0
                    hinge_arr = np.zeros(B, dtype=np.float64)
                    el_arr = np.zeros(B, dtype=np.float64)
                if np.ndim(seed_elastic_storage_pJ) == 0:
                    seed_el_arr = np.full(B, float(seed_elastic_storage_pJ), dtype=np.float64)
                else:
                    seed_el_arr = np.asarray(seed_elastic_storage_pJ, dtype=np.float64)
                    if seed_el_arr.ndim != 1 or seed_el_arr.shape != (B,):
                        raise ValueError(
                            f"seed_elastic_storage_pJ shape {seed_el_arr.shape} != expected ({B},)"
                        )
                mech_phys_ok = bool(
                    np.all(np.isfinite(fluid_arr))
                    and np.all(np.isfinite(hinge_arr))
                    and np.all(np.isfinite(el_arr))
                    and np.all(np.isfinite(seed_el_arr))
                    and np.all(fluid_arr >= -1.0e-13)
                    and np.all(hinge_arr >= -1.0e-13)
                    and np.all(el_arr >= -1.0e-13)
                    and np.all(seed_el_arr >= -1.0e-13)
                )
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    d_el = el_arr - seed_el_arr
                    mech_work_err = float(np.max(np.abs(work - (fluid_arr + hinge_arr + d_el))))

        # 6. Finiteness & physical limits across ALL cells and recorded minima
        def _checked_min(col: np.ndarray) -> float:
            if np.any(np.isnan(col)):
                return math.nan
            nonfinite = col[~np.isfinite(col)]
            if nonfinite.size > 0:
                return float(nonfinite[0])
            return float(np.min(col))

        er_col = required_cols["minimum_energy_ratio"]
        bio_col = required_cols["minimum_biochemical_uM"]
        min_er = _checked_min(er_col)
        min_bio = _checked_min(bio_col)

        readings_finite = (
            all(bool(np.all(np.isfinite(col))) for col in required_cols.values())
            and all(bool(np.all(np.isfinite(col))) for col in optional_cols.values())
            and (extents_arr is None or bool(np.all(np.isfinite(extents_arr))))
            and (cycles_arr is None or bool(np.all(np.isfinite(cycles_arr))))
        )
        minima_phys_ok = (
            bool(np.all(np.isfinite(er_col)) and np.all(er_col > 0.0))
            and bool(np.all(np.isfinite(bio_col)) and np.all(bio_col > 0.0))
            and (
                "minimum_pool_mM" not in optional_cols
                or bool(np.all(optional_cols["minimum_pool_mM"] >= 0.0))
            )
            and (
                "minimum_acceptor_mM" not in optional_cols
                or bool(np.all(optional_cols["minimum_acceptor_mM"] >= 0.0))
            )
            and (
                "minimum_step_heat_pJ" not in optional_cols
                or bool(np.all(optional_cols["minimum_step_heat_pJ"] >= -1.0e-13))
            )
            and (
                "energy_ratio" not in optional_cols
                or bool(np.all(optional_cols["energy_ratio"] >= 0.0))
            )
        )

        audit_ms = (time.perf_counter() - t0) * 1000.0
        passed = (
            readings_finite
            and x_phys_ok
            and seed_phys_ok
            and delta_phys_ok
            and minima_phys_ok
            and math.isfinite(world_err)
            and world_err < world_tol_pJ
            and math.isfinite(inv_err)
            and inv_err < inv_tol_uM
            and math.isfinite(volt_err_mV)
            and volt_err_mV < volt_tol_mV
            and (stoich_err is None or (math.isfinite(stoich_err) and stoich_err < stoich_tol_uM))
            and (pools_err is None or (math.isfinite(pools_err) and pools_err < pools_tol_mM))
            and (
                cell_work_err is None
                or (math.isfinite(cell_work_err) and cell_work_err < work_tol_pJ)
            )
            and (
                net_work_err is None
                or (math.isfinite(net_work_err) and net_work_err < work_tol_pJ)
            )
            and mech_phys_ok
            and (
                mech_work_err is None
                or (math.isfinite(mech_work_err) and mech_work_err < work_tol_pJ)
            )
            and switch_phys_ok
            and (
                switch_work_err is None
                or (math.isfinite(switch_work_err) and switch_work_err < work_tol_pJ)
            )
            and (jump_copy_err is None or jump_copy_err == 0)
            and (eff_mode != "study" or len(unmeasured) == 0)
        )
        return AuditSummary(
            n_cells=B,
            audit_ms=audit_ms,
            max_world_pJ=world_err,
            max_inventory_uM=inv_err,
            max_stoich_uM=stoich_err,
            max_voltage_mV=volt_err_mV,
            min_energy_ratio=min_er,
            min_biochemical_uM=min_bio,
            passed=passed,
            mode=eff_mode,
            max_pools_mM=pools_err,
            max_cell_work_pJ=cell_work_err,
            max_network_work_pJ=net_work_err,
            unmeasured_checks=tuple(unmeasured),
            max_mechanical_work_pJ=mech_work_err,
            max_switch_work_pJ=switch_work_err,
            max_jump_copy_err=jump_copy_err,
        )

    def verify_planted_fault(
        self,
        seed_x: np.ndarray,
        seed_delta: np.ndarray,
        final_view: np.ndarray,
        final_delta: np.ndarray,
        final_x: np.ndarray,
        final_extents: np.ndarray | None,
        *,
        final_cycles: np.ndarray | None = None,
        view_row: Mapping[str, int],
        species_index: int = 0,
        eps_uM: float = 1e-6,
        eps_pJ: float = 1e-6,
        final_jump_copies: np.ndarray | None = None,
        switch_heat_pJ: np.ndarray | None = None,
        switch_dG_pJ: np.ndarray | None = None,
        initial_ring_states: np.ndarray | None = None,
        final_ring_states: np.ndarray | None = None,
        initial_motor_states: np.ndarray | None = None,
        final_motor_states: np.ndarray | None = None,
        final_native_ring_states: np.ndarray | None = None,
        decoupled_native_ring: bool | None = None,
        use_direction_log: bool | None = None,
        policies: Sequence[int | str | PolicyMode] | np.ndarray | None = None,
    ) -> AuditSummary:
        """Verify independent accounting fails closed on species and cancelling-work faults."""
        fx = np.asarray(final_x, dtype=np.float64)
        fd = np.asarray(final_delta, dtype=np.float64)
        fv = np.asarray(final_view, dtype=np.float64)
        if fx.ndim != 2 or fx.shape[0] < 1 or fx.shape[1] != self.n_internal:
            raise ValueError(
                f"final_x must have shape (B, {self.n_internal}) with B >= 1, got {fx.shape}"
            )
        B = int(fx.shape[0])
        if fd.ndim != 2 or fd.shape != (B, self.n_pools):
            raise ValueError(f"final_delta shape {fd.shape} != expected ({B}, {self.n_pools})")
        if fv.ndim != 2 or fv.shape[0] != B:
            raise ValueError(f"final_view batch size {fv.shape} != expected ({B}, ...)")
        if final_extents is not None:
            fe = np.asarray(final_extents, dtype=np.float64)
            if fe.ndim != 2 or fe.shape != (B, self.n_reactions):
                raise ValueError(
                    f"final_extents shape {fe.shape} != expected ({B}, {self.n_reactions})"
                )
        if final_cycles is not None:
            fc = np.asarray(final_cycles, dtype=np.float64)
            if fc.ndim != 2 or fc.shape != (B, self.n_cycles):
                raise ValueError(
                    f"final_cycles shape {fc.shape} != expected ({B}, {self.n_cycles})"
                )

        bad_x = fx[:1].copy()
        bad_x[0, int(species_index)] += float(eps_uM)
        sx_1 = seed_x[:1] if np.ndim(seed_x) == 2 else seed_x
        sd_1 = seed_delta[:1] if np.ndim(seed_delta) == 2 else seed_delta
        pol_1: list[int | str | PolicyMode] | None = None
        pol_full_ids: list[int] | None = None
        if policies is not None:
            if isinstance(policies, (str, bytes, bytearray)):
                raise ValueError("policies must be a 1D sequence or ndarray of length B")
            if isinstance(policies, np.ndarray):
                if policies.ndim != 1 or policies.shape != (B,) or policies.dtype == np.bool_:
                    raise ValueError(
                        f"policies must be a 1D non-bool array of length {B}, got "
                        f"shape={policies.shape}, dtype={policies.dtype}"
                    )
                pol_l = policies.tolist()
            else:
                pol_l = list(policies)
                if len(pol_l) != B:
                    raise ValueError(f"policies length {len(pol_l)} != expected {B}")
            pol_full_ids = [int(parse_policy_mode(p)) for p in pol_l]
            pol_1 = [pol_l[0]]
        decoupled_1: bool | None = None
        if decoupled_native_ring is not None:
            if not isinstance(decoupled_native_ring, (bool, np.bool_)):
                raise ValueError(
                    "decoupled_native_ring must be a bool or None, "
                    f"got {decoupled_native_ring!r}"
                )
            dec_b = bool(decoupled_native_ring)
            if dec_b and pol_full_ids is not None and not any(
                p == int(PolicyMode.IMPOSED_DIRECTION_TAPE) for p in pol_full_ids
            ):
                raise ValueError(
                    "decoupled_native_ring=True requires at least one "
                    "PolicyMode.IMPOSED_DIRECTION_TAPE policy in verify_planted_fault"
                )
            if (
                dec_b
                and pol_full_ids is not None
                and pol_full_ids[0] != int(PolicyMode.IMPOSED_DIRECTION_TAPE)
            ):
                decoupled_1 = None
            else:
                decoupled_1 = dec_b
        if (
            final_motor_states is not None
            and np.ndim(final_motor_states) == 2
            and np.asarray(final_motor_states).shape[0] != B
        ):
            raise ValueError(
                f"final_motor_states shape {np.asarray(final_motor_states).shape} "
                f"!= expected ({B}, {self.n_shafts})"
            )
        if (
            final_native_ring_states is not None
            and np.ndim(final_native_ring_states) == 2
            and np.asarray(final_native_ring_states).shape[0] != B
        ):
            raise ValueError(
                f"final_native_ring_states shape {np.asarray(final_native_ring_states).shape} "
                f"!= expected ({B}, {self.n_shafts})"
            )
        if (
            final_motor_states is not None
            and final_native_ring_states is not None
            and np.ndim(final_motor_states) == 2
            and np.ndim(final_native_ring_states) == 2
        ):
            fm_chk = np.asarray(final_motor_states)
            fnr_chk = np.asarray(final_native_ring_states)
            if (
                fm_chk.shape == (B, self.n_shafts)
                and fnr_chk.shape == (B, self.n_shafts)
                and fm_chk.dtype != np.bool_
                and fnr_chk.dtype != np.bool_
                and np.issubdtype(fm_chk.dtype, np.integer)
                and np.issubdtype(fnr_chk.dtype, np.integer)
                and not bool(np.array_equal(fm_chk, fnr_chk))
            ):
                raise ValueError(
                    "final_motor_states disagrees with final_native_ring_states in "
                    "verify_planted_fault"
                )
        fm_1 = (
            final_motor_states[:1]
            if (final_motor_states is not None and np.ndim(final_motor_states) == 2)
            else final_motor_states
        )
        fnr_1 = (
            final_native_ring_states[:1]
            if (final_native_ring_states is not None and np.ndim(final_native_ring_states) == 2)
            else final_native_ring_states
        )
        res = self.audit_batch(
            sx_1,
            sd_1,
            fv[:1],
            fd[:1],
            bad_x,
            final_extents[:1] if final_extents is not None else None,
            final_cycles=final_cycles[:1] if final_cycles is not None else None,
            view_row=view_row,
            final_jump_copies=final_jump_copies[:1] if final_jump_copies is not None else None,
            switch_heat_pJ=switch_heat_pJ[:1] if switch_heat_pJ is not None else None,
            switch_dG_pJ=switch_dG_pJ[:1] if switch_dG_pJ is not None else None,
            initial_ring_states=(
                initial_ring_states[:1]
                if (initial_ring_states is not None and np.ndim(initial_ring_states) == 2)
                else initial_ring_states
            ),
            final_ring_states=final_ring_states[:1] if final_ring_states is not None else None,
            initial_motor_states=(
                initial_motor_states[:1]
                if (initial_motor_states is not None and np.ndim(initial_motor_states) == 2)
                else initial_motor_states
            ),
            final_motor_states=fm_1,
            final_native_ring_states=fnr_1,
            decoupled_native_ring=decoupled_1,
            use_direction_log=use_direction_log,
            policies=pol_1,
        )
        if res.passed:
            raise AssertionError(
                f"Planted fault ({eps_uM} uM on species {species_index}) was NOT caught: {res}"
            )
        if final_extents is not None and final_cycles is not None:
            bad_view = fv[:1].copy()
            bad_view[0, view_row["body_heat_pJ"]] += float(eps_pJ)
            bad_view[0, view_row["bath_pJ"]] += float(eps_pJ)
            res_cancel = self.audit_batch(
                sx_1,
                sd_1,
                bad_view,
                fd[:1],
                fx[:1],
                final_extents[:1],
                final_cycles=final_cycles[:1],
                view_row=view_row,
                final_jump_copies=final_jump_copies[:1] if final_jump_copies is not None else None,
                switch_heat_pJ=switch_heat_pJ[:1] if switch_heat_pJ is not None else None,
                switch_dG_pJ=switch_dG_pJ[:1] if switch_dG_pJ is not None else None,
                initial_ring_states=(
                    initial_ring_states[:1]
                    if (initial_ring_states is not None and np.ndim(initial_ring_states) == 2)
                    else initial_ring_states
                ),
                final_ring_states=final_ring_states[:1] if final_ring_states is not None else None,
                initial_motor_states=(
                    initial_motor_states[:1]
                    if (initial_motor_states is not None and np.ndim(initial_motor_states) == 2)
                    else initial_motor_states
                ),
                final_motor_states=fm_1,
                final_native_ring_states=fnr_1,
                decoupled_native_ring=decoupled_1,
                use_direction_log=use_direction_log,
                policies=pol_1,
            )
            if res_cancel.passed:
                raise AssertionError(
                    f"Cancelling heat+bath planted fault ({eps_pJ} pJ) was NOT caught: {res_cancel}"
                )
        return res

    # ------------------------------------------------------------------
    # Lossless JSON serialization
    # ------------------------------------------------------------------
    def to_dict(
        self,
        *,
        sidecar_dir: Path | str | None = None,
        save_external_tables: bool = True,
        table_prefix: str | None = None,
    ) -> dict[str, Any]:
        """Serialize the complete IR to a JSON-compatible dictionary."""
        motor_d = asdict(self.motor)
        motor_arr_keys = (
            "motor_body",
            "motor_gears",
            "grouped_resistance",
            "hydro_coupling",
            "fluid_coeffs",
        )
        for k in motor_arr_keys:
            motor_d[k] = getattr(self.motor, k).tolist()
        sig_d = asdict(self.signaling)
        for k in (
            "setpoint", "abundance", "mixture", "chain_totals", "mark_weight",
            "mark_class", "site_access", "writing_class", "demand", "budget",
            "half_sat", "renewal_k", "renewal_ref",
        ):
            sig_d[k] = getattr(self.signaling, k).tolist()
        out: dict[str, Any] = {
            "schema": self.schema,
            "name": self.name,
            "sha256": self.sha256,
            "species": [asdict(s) for s in self.species],
            "pools": [asdict(p) for p in self.pools],
            "reactions": [asdict(r) for r in self.reactions],
            "cycles": [asdict(c) for c in self.cycles],
            "pool_roles": asdict(self.pool_roles),
            "signal_roles": asdict(self.signal_roles),
            "capacitor": asdict(self.capacitor),
            "motor": motor_d,
            "signaling": sig_d,
            "arrays": {
                "model_initial": self.model_initial.tolist(),
                "outside": self.outside.tolist(),
                "free_kinetic0": self.free_kinetic0.tolist(),
                "mu_out": self.mu_out.tolist(),
                "gibbs_ref": self.gibbs_ref.tolist(),
                "gibbs_mu": self.gibbs_mu.tolist(),
                "pool_valence": self.pool_valence.tolist(),
                "inside_nu": self.inside_nu.tolist(),
                "outside_nu": self.outside_nu.tolist(),
                "drive0": self.drive0.tolist(),
                "charge_nu": self.charge_nu.tolist(),
                "capacity": self.capacity.tolist(),
                "share": self.share.tolist(),
                "km": self.km.tolist(),
                "sat_index": self.sat_index.tolist(),
                "outside_activity": self.outside_activity.tolist(),
                "body_mu": self.body_mu.tolist(),
                "signal0": self.signal0.tolist(),
                "start_delta": self.start_delta.tolist(),
                "signal_mu": self.signal_mu.tolist(),
                "signal_z": self.signal_z.tolist(),
                "port_map": self.port_map.tolist(),
                "port_external": self.port_external.tolist(),
                "inventory_matrix": (
                    None if self.inventory_matrix is None else self.inventory_matrix.tolist()
                ),
            },
        }
        if self.coupled_activity_lut is not None:
            lut_tname = "coupled_activity_lut_coeffs"
            if table_prefix is not None:
                safe_pref = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(table_prefix)).strip("._")
                if safe_pref:
                    lut_tname = f"{safe_pref}_coupled_activity_lut_coeffs"
            out["coupled_activity_lut"] = self.coupled_activity_lut.to_dict(
                sidecar_dir=sidecar_dir,
                save_external=save_external_tables,
                table_name=lut_tname,
            )
        if self.stokes_pivot is not None:
            out["stokes_pivot"] = self.stokes_pivot.to_dict()
        if self.discrete_jumps is not None:
            out["discrete_jumps"] = self.discrete_jumps.to_dict()
        if self.switch_rings is not None:
            sw_prefix = "switch_rings"
            if table_prefix is not None:
                safe_pref = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(table_prefix)).strip("._")
                if safe_pref:
                    sw_prefix = f"{safe_pref}_switch_rings"
            out["switch_rings"] = self.switch_rings.to_dict(
                sidecar_dir=sidecar_dir,
                save_external=save_external_tables,
                table_prefix=sw_prefix,
            )
        return out

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        sidecar_dir: Path | str | None = None,
    ) -> FusedGraphIR:
        """Deserialize a ``FusedGraphIR`` from a dictionary produced by ``to_dict``."""
        if data.get("schema") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported FusedGraphIR schema: {data.get('schema')!r}")
        species = tuple(
            SpeciesSpec(
                id=int(s["id"]),
                name=str(s["name"]),
                kind=str(s["kind"]),
                valence=float(s["valence"]),
                mu0=float(s["mu0"]),
                initial=float(s["initial"]),
                atoms=tuple(int(a) for a in s.get("atoms", ())),
                pool_map=int(s.get("pool_map", -1)),
            )
            for s in data["species"]
        )
        pools = tuple(
            SpeciesSpec(
                id=int(p["id"]),
                name=str(p["name"]),
                kind=str(p["kind"]),
                valence=float(p["valence"]),
                mu0=float(p["mu0"]),
                initial=float(p["initial"]),
                atoms=tuple(int(a) for a in p.get("atoms", ())),
                pool_map=int(p.get("pool_map", -1)),
            )
            for p in data["pools"]
        )
        reactions = tuple(
            ReactionSpec(
                id=int(r["id"]),
                name=str(r["name"]),
                reactants=tuple(int(x) for x in r["reactants"]),
                products=tuple(int(x) for x in r["products"]),
                k_fwd=float(r["k_fwd"]),
                k_rev=float(r["k_rev"]),
                modifier=ModifierSpec(**r["modifier"]),
            )
            for r in data["reactions"]
        )
        cycles = tuple(
            ActiveCycleSpec(
                id=int(c["id"]),
                name=str(c["name"]),
                active=bool(c["active"]),
                capacity=float(c["capacity"]),
                drive0=float(c["drive0"]),
                share=float(c["share"]),
                charge_nu=float(c["charge_nu"]),
                outside_activity=float(c["outside_activity"]),
                inside_nu=tuple((int(i), float(v)) for i, v in c["inside_nu"]),
                outside_nu=tuple((int(i), float(v)) for i, v in c["outside_nu"]),
                saturation=tuple((int(i), float(v)) for i, v in c["saturation"]),
                regulation_slot=int(c.get("regulation_slot", -1)),
            )
            for c in data["cycles"]
        )
        pr_d = dict(data["pool_roles"])
        pr_d["reg_cycle_ids"] = tuple(int(x) for x in pr_d["reg_cycle_ids"])
        pool_roles = PoolRoleBindings(**pr_d)
        signal_roles = SignalRoleBindings(**data["signal_roles"])
        capacitor = BufferCapacitorParams(**data["capacitor"])
        md = dict(data["motor"])
        motor_arr_keys = (
            "motor_body",
            "motor_gears",
            "grouped_resistance",
            "hydro_coupling",
            "fluid_coeffs",
        )
        for k in motor_arr_keys:
            md[k] = np.asarray(md[k], dtype=np.float64)
        motor = MotorMechanicsParams(**md)
        sd = dict(data["signaling"])
        sd["class_names"] = tuple(str(x) for x in sd["class_names"])
        sd["class_site_counts"] = tuple(int(x) for x in sd["class_site_counts"])
        for k in (
            "setpoint", "abundance", "mixture", "chain_totals", "mark_weight",
            "site_access", "demand", "budget", "half_sat", "renewal_k", "renewal_ref",
        ):
            sd[k] = np.asarray(sd[k], dtype=np.float64)
        for k in ("mark_class", "writing_class"):
            sd[k] = np.asarray(sd[k], dtype=np.int32)
        signaling = SignalingArrayParams(**sd)
        arrs = data["arrays"]
        inv = arrs.get("inventory_matrix")
        lut_raw = data.get("coupled_activity_lut")
        coupled_activity_lut = (
            None
            if lut_raw is None
            else CoupledActivityLutSpec.from_dict(lut_raw, sidecar_dir=sidecar_dir)
        )
        pivot_raw = data.get("stokes_pivot")
        stokes_pivot = None if pivot_raw is None else StokesPivotSpec.from_dict(pivot_raw)
        jump_raw = data.get("discrete_jumps")
        discrete_jumps = None if jump_raw is None else DiscreteJumpSpec.from_dict(jump_raw)
        sw_raw = data.get("switch_rings")
        switch_rings = (
            None
            if sw_raw is None
            else SwitchRingSpec.from_dict(sw_raw, sidecar_dir=sidecar_dir)
        )
        return cls.create(
            name=str(data["name"]),
            species=species,
            pools=pools,
            reactions=reactions,
            cycles=cycles,
            pool_roles=pool_roles,
            signal_roles=signal_roles,
            capacitor=capacitor,
            motor=motor,
            signaling=signaling,
            model_initial=np.asarray(arrs["model_initial"], dtype=np.float64),
            outside=np.asarray(arrs["outside"], dtype=np.float64),
            free_kinetic0=np.asarray(arrs["free_kinetic0"], dtype=np.float64),
            mu_out=np.asarray(arrs["mu_out"], dtype=np.float64),
            gibbs_ref=np.asarray(arrs["gibbs_ref"], dtype=np.float64),
            gibbs_mu=np.asarray(arrs["gibbs_mu"], dtype=np.float64),
            pool_valence=np.asarray(arrs["pool_valence"], dtype=np.float64),
            inside_nu=np.asarray(arrs["inside_nu"], dtype=np.float64),
            outside_nu=np.asarray(arrs["outside_nu"], dtype=np.float64),
            drive0=np.asarray(arrs["drive0"], dtype=np.float64),
            charge_nu=np.asarray(arrs["charge_nu"], dtype=np.float64),
            capacity=np.asarray(arrs["capacity"], dtype=np.float64),
            share=np.asarray(arrs["share"], dtype=np.float64),
            km=np.asarray(arrs["km"], dtype=np.float64),
            sat_index=np.asarray(arrs["sat_index"], dtype=np.int32),
            outside_activity=np.asarray(arrs["outside_activity"], dtype=np.float64),
            body_mu=np.asarray(arrs["body_mu"], dtype=np.float64),
            signal0=np.asarray(arrs["signal0"], dtype=np.float64),
            start_delta=np.asarray(arrs["start_delta"], dtype=np.float64),
            signal_mu=np.asarray(arrs["signal_mu"], dtype=np.float64),
            signal_z=np.asarray(arrs["signal_z"], dtype=np.float64),
            port_map=np.asarray(arrs["port_map"], dtype=np.int32),
            port_external=np.asarray(arrs["port_external"], dtype=np.int32),
            inventory_matrix=None if inv is None else np.asarray(inv, dtype=np.float64),
            coupled_activity_lut=coupled_activity_lut,
            stokes_pivot=stokes_pivot,
            discrete_jumps=discrete_jumps,
            switch_rings=switch_rings,
        )

    def export_json(
        self,
        out_path: Path,
        *,
        save_external_tables: bool = True,
    ) -> Path:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict(
            sidecar_dir=out_p.parent,
            save_external_tables=save_external_tables,
            table_prefix=out_p.stem,
        )
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return out_p

    @classmethod
    def load_json(cls, path: Path) -> FusedGraphIR:
        in_p = Path(path)
        return cls.from_dict(
            json.loads(in_p.read_text(encoding="utf-8")),
            sidecar_dir=in_p.parent,
        )


# ---------------------------------------------------------------------------
# Neutral self-consistent synthetic swimmer IR for standalone open-source tests
# ---------------------------------------------------------------------------


def build_minimal_swimmer_ir(
    *,
    name: str = "synthetic_minimal_swimmer",
    include_site_classes: bool = True,
) -> FusedGraphIR:
    """Build a compact, thermodynamically valid neutral swimmer IR for unit/GPU testing.

    Every reaction satisfies exact charge balance, moiety inventory conservation,
    and detailed balance ``ln(k_fwd / k_rev) = sum_L mu0 - sum_R mu0``; every
    active bioenergetic cycle satisfies exact free-energy drive closure.
    """
    # 10 bulk pools:
    # 0: H (buffered proton), 1: B (buffer), 2: Sub (field substrate),
    # 3: Qox, 4: Qred, 5: Ehi (high-energy), 6: Elo (low-energy),
    # 7: Pi, 8: Acc (acceptor/O2), 9: Solv (solvent/water)
    pool_names = ("H", "B", "Sub", "Qox", "Qred", "Ehi", "Elo", "Pi", "Acc", "Solv")
    n_pools = len(pool_names)
    pool_valence = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    c0 = 1000.0  # standard 1 M in mM
    kd = 1.0e-4  # mM (pKa = 7.0)
    buffer_total = 40.0  # mM
    h_free0 = 2.5e-5  # mM (~pH 7.6)
    hb0 = buffer_total * h_free0 / (kd + h_free0)
    h_tot0 = h_free0 + hb0

    model_initial = np.array(
        [h_tot0, buffer_total, 0.5, 2.0, 2.0, 5.0, 1.0, 10.0, 0.2, 55000.0],
        dtype=np.float64,
    )
    outside = np.array(
        [1.0e-4, 1.0, 0.0185, 1.0, 1.0, 1.0, 1.0, 1.0, 0.22, 55000.0],
        dtype=np.float64,
    )
    free_kinetic0 = model_initial.copy()
    free_kinetic0[0] = h_free0
    free_for_gibbs = free_kinetic0.copy()
    free_for_gibbs[1] = buffer_total - hb0
    gibbs_ref = np.r_[free_for_gibbs, hb0]

    # Pool standard chemical potentials (dimensionless mu0 / RT) chosen near
    # steady operating balance so all cycle affinities are O(1-3 kT).
    # Buffer equilibrium condition: mu0_HB - mu0_H - mu0_B = ln(kd / c0).
    pool_mu0 = np.array([0.0, 0.0, 2.0, 2.0, 2.0, 12.0, 4.0, 0.0, 12.0, 0.0], dtype=np.float64)
    hb_mu0 = pool_mu0[0] + pool_mu0[1] + math.log(kd / c0)
    gibbs_mu = np.r_[pool_mu0, hb_mu0] + np.log(gibbs_ref / c0)
    mu_out = pool_mu0 + np.log(outside / c0)
    body_mu = pool_mu0 - math.log(c0)

    v0 = -0.14  # V (-140 mV)
    temp_k = 298.15
    k_b = 1.380649e-23
    n_avogadro = 6.02214076e23
    q_elem = 1.602176634e-19
    thermal = k_b * temp_k / q_elem
    vol = 1.0e-15  # L (1 fL)
    kb_pJ = k_b * temp_k * 1.0e12
    ions_per_mM = n_avogadro * 1.0e-3 * vol
    rt_vol = kb_pJ * ions_per_mM  # exact: R * T * vol * (1 mM) in pJ
    cap_F = 1.0e-13  # F (100 fF)
    faraday = n_avogadro * q_elem
    voltage_scale = (faraday * 1.0e-3 * vol) / cap_F  # V / mM net charge

    capacitor = BufferCapacitorParams(
        v0=v0,
        voltage_scale=voltage_scale,
        thermal=thermal,
        volume=vol,
        gibbs_scale=rt_vol,
        kb_pJ=kb_pJ,
        capacitance=cap_F,
        ions=ions_per_mM,
        kd=kd,
        buffer_total=buffer_total,
        bath_pH=-math.log10(outside[0] / 1000.0),
        leak_scale=1.5e-2,
    )

    # 3 active bioenergetic cycles with exact drive0 closure and bounded O(1 kT) affinities:
    # Cycle 0 (proton_pump): Qred + Acc + 2 H_in -> Qox + 2 H_out
    # Cycle 1 (energy_synth): Elo + Pi + 3 H_out -> Ehi + 3 H_in
    # Cycle 2 (substrate_import): Sub_out + Qox -> Sub_in + Qred
    n_cycles = 3
    inside_nu = np.zeros((n_cycles, n_pools), dtype=np.float64)
    outside_nu = np.zeros((n_cycles, n_pools), dtype=np.float64)
    inside_nu[0, [0, 3, 4, 8]] = [-2.0, 1.0, -1.0, -1.0]
    outside_nu[0, [0]] = [2.0]
    inside_nu[1, [0, 5, 6, 7]] = [3.0, 1.0, -1.0, -1.0]
    outside_nu[1, [0]] = [-3.0]
    inside_nu[2, [2, 3, 4]] = [1.0, -1.0, 1.0]
    outside_nu[2, [2]] = [-1.0]

    charge_nu = inside_nu @ pool_valence
    mu_in0 = pool_mu0 + np.log(free_kinetic0 / c0) + pool_valence * (v0 / thermal)
    drive0 = inside_nu @ mu_in0 + outside_nu @ mu_out
    capacity = np.array([0.05, 0.05, 0.02], dtype=np.float64)
    share = np.array([6.0, 6.0, 6.0], dtype=np.float64)
    outside_activity = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    km = np.array([[0.2, 0.05], [0.5, 0.0], [0.01, 0.0]], dtype=np.float64)
    sat_index = np.array([[4, 8], [6, 0], [n_pools + 2, 0]], dtype=np.int32)

    cycles = []
    cyc_names = ("proton_pump", "energy_synth", "substrate_import")
    for k in range(n_cycles):
        cycles.append(
            ActiveCycleSpec(
                id=k,
                name=cyc_names[k],
                active=True,
                capacity=float(capacity[k]),
                drive0=float(drive0[k]),
                share=float(share[k]),
                charge_nu=float(charge_nu[k]),
                outside_activity=float(outside_activity[k]),
                inside_nu=tuple(
                    (i, float(inside_nu[k, i]))
                    for i in range(n_pools)
                    if inside_nu[k, i] != 0.0
                ),
                outside_nu=tuple(
                    (i, float(outside_nu[k, i]))
                    for i in range(n_pools)
                    if outside_nu[k, i] != 0.0
                ),
                saturation=tuple(
                    (int(sat_index[k, m]), float(km[k, m]))
                    for m in range(km.shape[1])
                    if km[k, m] != 0.0
                ),
                regulation_slot=-1,
            )
        )

    # 5-shaft rotary motor hydrodynamics (symmetric positive-definite resistance)
    n_shafts = 5
    motor_gears = np.zeros((n_shafts + 1, n_shafts), dtype=np.float64)
    motor_body = np.zeros((n_shafts + 1, 2, n_shafts), dtype=np.float64)
    grouped_resistance = np.zeros((n_shafts + 1, 2, 2), dtype=np.float64)
    hydro_coupling = np.zeros((n_shafts + 1, n_shafts), dtype=np.float64)
    for cw in range(n_shafts + 1):
        for n in range(n_shafts):
            is_cw = n < cw
            motor_gears[cw, n] = -1.0 if is_cw else 1.0
            motor_body[cw, 0, n] = 0.008 if not is_cw else -0.002
            motor_body[cw, 1, n] = -0.03 if not is_cw else 0.03
            hydro_coupling[cw, n] = -0.15 if not is_cw else 0.05
        if cw in (0, n_shafts):
            grouped_resistance[cw, 0, 0] = 0.015
        else:
            grouped_resistance[cw, 0, 0] = 0.016
            grouped_resistance[cw, 1, 1] = 0.014
            grouped_resistance[cw, 0, 1] = 0.001
            grouped_resistance[cw, 1, 0] = 0.001
    fluid_coeffs = np.array([15.0, 2.5, 18.0, 4.0], dtype=np.float64)

    motor = MotorMechanicsParams(
        n_shafts=n_shafts,
        angle=2.0 * math.pi / 26.0,
        attempt_s=2200.0,
        intermediate=4.0,
        pause_factor=1.0e3,
        base_entry=1.2,
        bias=0.1,
        diffusion=0.062,
        release_fraction=0.25,
        cw_access=0.5,
        disrupt_tau=0.08,
        recover_tau=0.15,
        angle_gain=0.15,
        prop_n0=34.0,
        prop_fraction0=0.35,
        prop_gain=0.1,
        prop_limit=3.0,
        prop_hill=10.0,
        prop_rest_logit=math.log(0.1 / 0.9),
        unit_to_uM=0.01,
        bundle_enabled=True,
        cw_exchange_gate_enabled=True,
        motor_body=motor_body,
        motor_gears=motor_gears,
        grouped_resistance=grouped_resistance,
        hydro_coupling=hydro_coupling,
        fluid_coeffs=fluid_coeffs,
    )

    # Internal biochemical species:
    # 0: sig_base (unmodified effector)
    # 1: sig_act  (activated effector, drives power_binding)
    # 2: donor    (write cofactor)
    # 3: byprod   (write byproduct)
    # 4: e_prod   (erase byproduct)
    # 5: e_cat    (erase catalyst)
    # 6: sens_free (free ligand sensor)
    # 7: sens_bound (ligand-bound sensor)
    # 8..22: 5 motor rings * 3 states (free, unbound_site, bound_site) = 15 species
    # 23..30: 2 site classes * 4 sites = 8 site species (when include_site_classes=True)
    ring_first = 8
    internal_defs: list[tuple[str, float, float, float]] = [
        ("sig_base", 0.0, 0.0, 4.0),
        ("sig_act", 0.0, 1.5, 2.0),
        ("donor", 0.0, 6.0, 20.0),
        ("byprod", 0.0, 1.0, 5.0),
        ("e_prod", 0.0, 0.5, 3.0),
        ("e_cat", 0.0, 0.0, 1.2),
        ("sens_free", 0.0, 0.0, 3.0),
        ("sens_bound", 0.0, -1.0, 1.5),
    ]
    for s in range(n_shafts):
        internal_defs.extend(
            [
                (f"ring{s}_free", 0.0, 0.0, 0.40),
                (f"ring{s}_open", 0.0, 0.0, 0.22),
                (f"ring{s}_occ", 0.0, 0.8, 0.12),
            ]
        )

    site_first = len(internal_defs) if include_site_classes else -1
    if include_site_classes:
        for cls_i in range(2):
            for st in range(4):
                internal_defs.append((f"site_c{cls_i}_m{st}", 0.0, 0.2 * st, 0.5))

    n_internal = len(internal_defs)

    # 5 boundary ports (species IDs n_internal .. n_internal + 4):
    # 0: p_Ehi (internal pool 5)
    # 1: p_Elo (internal pool 6)
    # 2: p_Pi  (internal pool 7)
    # 3: p_Sub (external field pool 2)
    # 4: p_Solv (internal pool 9)
    port_defs = [
        ("p_Ehi", 5, False),
        ("p_Elo", 6, False),
        ("p_Pi", 7, False),
        ("p_Sub", 2, True),
        ("p_Solv", 9, False),
    ]
    n_ports = len(port_defs)
    port_map = np.array([pm for _, pm, _ in port_defs], dtype=np.int32)
    port_external = np.array([1 if ext else 0 for _, _, ext in port_defs], dtype=np.int32)

    species_list: list[SpeciesSpec] = []
    signal0 = np.empty(n_internal, dtype=np.float64)
    signal_z = np.empty(n_internal, dtype=np.float64)
    signal_mu = np.empty(n_internal + n_ports, dtype=np.float64)
    for i, (nm, zv, mu_v, x0) in enumerate(internal_defs):
        signal0[i] = x0
        signal_z[i] = zv
        signal_mu[i] = mu_v
        species_list.append(
            SpeciesSpec(id=i, name=nm, kind="internal", valence=zv, mu0=mu_v, initial=x0)
        )
    for j, (nm, pm, is_ext) in enumerate(port_defs):
        idx = n_internal + j
        mu_v = float(body_mu[pm] - math.log(1000.0))
        init_v = float(1000.0 * (outside[pm] if is_ext else free_kinetic0[pm]))
        signal_mu[idx] = mu_v
        species_list.append(
            SpeciesSpec(
                id=idx,
                name=nm,
                kind="port_external" if is_ext else "port_internal",
                valence=float(pool_valence[pm]),
                mu0=mu_v,
                initial=init_v,
                pool_map=pm,
            )
        )

    pools_list = tuple(
        SpeciesSpec(
            id=i,
            name=pool_names[i],
            kind="pool",
            valence=float(pool_valence[i]),
            mu0=float(body_mu[i]),
            initial=float(model_initial[i]),
        )
        for i in range(n_pools)
    )

    p_ehi = n_internal + 0
    p_elo = n_internal + 1
    p_pi = n_internal + 2
    p_sub = n_internal + 3
    p_solv = n_internal + 4

    def _detailed_balance_pair(
        lhs: tuple[int, ...],
        rhs: tuple[int, ...],
        base_rate: float,
    ) -> tuple[float, float]:
        # ln(k_fwd / k_rev) = sum_L mu0 - sum_R mu0
        dmu = sum(float(signal_mu[i]) for i in lhs) - sum(float(signal_mu[j]) for j in rhs)
        scale_f = math.exp(0.5 * dmu)
        scale_r = math.exp(-0.5 * dmu)
        return base_rate * scale_f, base_rate * scale_r

    reactions: list[ReactionSpec] = []

    def _add_rxn(
        rname: str,
        lhs: tuple[int, ...],
        rhs: tuple[int, ...],
        base_rate: float,
        mod: ModifierSpec,
    ) -> int:
        rid = len(reactions)
        kf, kr = _detailed_balance_pair(lhs, rhs, base_rate)
        reactions.append(
            ReactionSpec(
                id=rid,
                name=rname,
                reactants=lhs,
                products=rhs,
                k_fwd=kf,
                k_rev=kr,
                modifier=mod,
            )
        )
        return rid

    # Pre-write reactions:
    # 0: sig_base + p_Ehi <-> sig_act + p_Elo (collective_gate gate_id=1)
    _add_rxn(
        "sig_activate",
        (0, p_ehi),
        (1, p_elo),
        1.0e-4,
        ModifierSpec(kind="collective_gate", gate_id=1),
    )
    # 1: sig_act <-> sig_base + p_Pi (power_binding)
    binding_rxn_id = _add_rxn(
        "sig_deactivate", (1,), (0, p_pi), 5.0e-4, ModifierSpec(kind="power_binding", exponent=1)
    )
    # 2: sens_free + p_Sub <-> sens_bound (mass_action)
    _add_rxn("sensor_bind", (6, p_sub), (7,), 5.0e-2, ModifierSpec(kind="mass_action"))

    # Motor ring reactions (exchange_first .. exchange_first + 2*n_shafts - 1, stride=2):
    exchange_first = len(reactions)
    for s in range(n_shafts):
        r0 = ring_first + 3 * s
        # exchange_s: ring_free <-> ring_open (rotor_direction_gate)
        _add_rxn(
            f"ring_exchange_{s}",
            (r0,),
            (r0 + 1,),
            0.25,
            ModifierSpec(kind="rotor_direction_gate", shaft=s),
        )
        # bind_s: ring_open + sig_act <-> ring_occ (collective_gate gate_id=4+s)
        _add_rxn(
            f"ring_bind_{s}",
            (r0 + 1, 1),
            (r0 + 2,),
            0.35,
            ModifierSpec(kind="collective_gate", gate_id=4 + s),
        )

    # Site write/erase pairs (2 classes * 3 linear chain edges = 6 pairs = 12 reactions)
    write_first = len(reactions)
    site_access_list: list[float] = []
    writing_class_list: list[int] = []
    if include_site_classes:
        for cls_i in range(2):
            base_s = site_first + 4 * cls_i
            for edge in range(3):
                lo_s = base_s + edge
                hi_s = base_s + edge + 1
                _add_rxn(
                    f"write_c{cls_i}_e{edge}",
                    (lo_s, 2),
                    (hi_s, 3),
                    1.0e-3,
                    ModifierSpec(
                        kind="site_write_erase", team_class=cls_i, direction=0, site_access=1.0
                    ),
                )
                site_access_list.append(1.0)
                writing_class_list.append(cls_i)
                _add_rxn(
                    f"erase_c{cls_i}_e{edge}",
                    (hi_s, p_solv),
                    (lo_s, 4),
                    1.0e-7,
                    ModifierSpec(
                        kind="site_write_erase", team_class=cls_i, direction=1, site_access=1.0
                    ),
                )
                site_access_list.append(1.0)
                writing_class_list.append(cls_i)
    write_end = len(reactions)

    # Post-write cofactor recycling reaction: byprod + e_prod + p_Ehi <-> donor + p_Elo + p_Pi
    _add_rxn(
        "cofactor_recycle",
        (3, 4, p_ehi),
        (2, p_elo, p_pi),
        1.0e-6,
        ModifierSpec(kind="mass_action"),
    )

    # Inventory matrix: conserved moieties across all reactions!
    # Row 0: sig_base + sig_act + sum_s ring_occ
    # Row 1: sens_free + sens_bound
    # Row 2: donor + byprod
    # Row 3: e_cat
    # Row 4..8: ring_free + ring_open + ring_occ per shaft
    # Row 9..10: site total per class (if include_site_classes)
    inv_rows: list[np.ndarray] = []
    r_sig = np.zeros(n_internal, dtype=np.float64)
    r_sig[0] = r_sig[1] = 1.0
    for s in range(n_shafts):
        r_sig[ring_first + 3 * s + 2] = 1.0
    inv_rows.append(r_sig)

    r_sens = np.zeros(n_internal, dtype=np.float64)
    r_sens[6] = r_sens[7] = 1.0
    inv_rows.append(r_sens)

    r_don = np.zeros(n_internal, dtype=np.float64)
    r_don[2] = r_don[3] = 1.0
    inv_rows.append(r_don)

    r_ecat = np.zeros(n_internal, dtype=np.float64)
    r_ecat[5] = 1.0
    inv_rows.append(r_ecat)

    for s in range(n_shafts):
        rr = np.zeros(n_internal, dtype=np.float64)
        rr[ring_first + 3 * s : ring_first + 3 * s + 3] = 1.0
        inv_rows.append(rr)

    if include_site_classes:
        for cls_i in range(2):
            rs = np.zeros(n_internal, dtype=np.float64)
            rs[site_first + 4 * cls_i : site_first + 4 * cls_i + 4] = 1.0
            inv_rows.append(rs)
    inventory_matrix = np.stack(inv_rows, axis=0)

    if include_site_classes:
        class_names = ("sensor_class_0", "sensor_class_1")
        class_site_counts = (4, 4)
        n_cls = 2
        tot_sites = 8
        mark_weight = np.array([0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float64)
        mark_class = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
        demand = np.ones((4, tot_sites), dtype=np.float64) * 0.25
        budget = np.ones((n_cls, 2), dtype=np.float64) * 1.5
        half_sat = np.ones((n_cls, 2), dtype=np.float64) * 2.0
        setpoint = np.array([1.5, 1.5], dtype=np.float64)
        abundance = np.array([0.5, 0.5], dtype=np.float64)
        mixture = np.array([[0.8, 0.2], [0.2, 0.8]], dtype=np.float64)
        chain_totals = np.array([2.0, 2.0], dtype=np.float64)
        pmf_cls = 1
    else:
        class_names = ("sensor_class_0",)
        class_site_counts = (0,)
        n_cls = 1
        tot_sites = 0
        mark_weight = np.zeros(0, dtype=np.float64)
        mark_class = np.zeros(0, dtype=np.int32)
        demand = np.zeros((4, 0), dtype=np.float64)
        budget = np.ones((1, 2), dtype=np.float64)
        half_sat = np.ones((1, 2), dtype=np.float64)
        setpoint = np.zeros(1, dtype=np.float64)
        abundance = np.ones(1, dtype=np.float64)
        mixture = np.ones((1, 1), dtype=np.float64)
        chain_totals = np.ones(1, dtype=np.float64)
        pmf_cls = 0

    signaling = SignalingArrayParams(
        class_names=class_names,
        class_site_counts=class_site_counts,
        setpoint=setpoint,
        abundance=abundance,
        mixture=mixture,
        chain_totals=chain_totals,
        mark_weight=mark_weight,
        mark_class=mark_class,
        site_access=np.array(site_access_list, dtype=np.float64),
        writing_class=np.array(writing_class_list, dtype=np.int32),
        demand=demand,
        budget=budget,
        half_sat=half_sat,
        renewal_k=np.array([100.0, 10.0, 10.0], dtype=np.float64),
        renewal_ref=np.array([5000.0, 50.0, 50.0], dtype=np.float64),
        energy_half=500.0,
        basal_act=0.35,
        rest_logit=math.log(0.35 / 0.65),
        rest_carrier_fallback=0.5,
        total_carrier_fallback=1.0,
        rest_bound=1.5 / 4.5,
        total_ligand_class=4.5,
        rest_q=0.5,
        rest_pmf=-175.0,
        team_gain=2.0,
        site_logit=0.8,
        engagement_logit=1.2,
        carrier_report_logit=0.0,
        redox_logit=0.5,
        pmf_logit=0.5,
        pmf_scale_mV=30.0,
        rest_h=float(1000.0 * h_free0),
        rest_carrier_primary=0.5,
        total_carrier_primary=1.0,
        energy_redox_gain=0.5,
        energy_proton_gain=0.5,
        binding_ref=2.0,
        write_k_act=0.5,
        erase_k_act=0.5,
        use_sensor_feedback=False,
        use_primary_carrier=False,
        finite_energy=True,
        workload_competition=include_site_classes,
        renewal_enabled=False,
        activity_factor_enabled=include_site_classes,
        power_binding_enabled=True,
        binding_exponent=1,
    )

    pool_roles = PoolRoleBindings(
        proton_pool=0,
        buffer_pool=1,
        field_pool=2,
        redox_ox_pool=3,
        redox_red_pool=4,
        energy_high_pool=5,
        energy_low_pool=6,
        oxygen_pool=8,
        reg_substrate_pool=-1,
        reg_cycle_ids=(-1, -1, -1),
        reg_u0=1.0,
        reg_v0=1.0,
        reg_weight=0.0,
        valve_low_cycle=-1,
        valve_high_cycle=-1,
    )

    signal_roles = SignalRoleBindings(
        ring_first=ring_first,
        site_first=site_first,
        write_first=write_first,
        write_end=write_end,
        exchange_first=exchange_first,
        exchange_stride=2,
        renewal_rxn_id=-1,
        binding_rxn_id=binding_rxn_id,
        redox_ox_idx=-1,
        redox_red_idx=-1,
        proton_bound_idx=-1,
        proton_free_idx=-1,
        proton_port_idx=-1,
        carrier_primary_idx=-1,
        carrier_fallback_idx=-1,
        ligand_bound_idx=7,
        ligand_team_class=0,
        pmf_team_class=pmf_cls,
        donor_idx=2,
        byproduct_idx=3,
        erase_cosubstrate_idx=p_solv,
        erase_product_idx=4,
        erase_enzyme_idx=5,
        binding_regulator_idx=1,
        energy_port_idx=p_ehi,
        reductant_port_idx=-1,
        carbon_port_idx=-1,
        field_port_idx=p_sub,
    )

    return FusedGraphIR.create(
        name=name,
        species=species_list,
        pools=pools_list,
        reactions=reactions,
        cycles=cycles,
        pool_roles=pool_roles,
        signal_roles=signal_roles,
        capacitor=capacitor,
        motor=motor,
        signaling=signaling,
        model_initial=model_initial,
        outside=outside,
        free_kinetic0=free_kinetic0,
        mu_out=mu_out,
        gibbs_ref=gibbs_ref,
        gibbs_mu=gibbs_mu,
        pool_valence=pool_valence,
        inside_nu=inside_nu,
        outside_nu=outside_nu,
        drive0=drive0,
        charge_nu=charge_nu,
        capacity=capacity,
        share=share,
        km=km,
        sat_index=sat_index,
        outside_activity=outside_activity,
        body_mu=body_mu,
        signal0=signal0,
        start_delta=np.zeros(n_pools, dtype=np.float64),
        signal_mu=signal_mu,
        signal_z=signal_z,
        port_map=port_map,
        port_external=port_external,
        inventory_matrix=inventory_matrix,
    )
