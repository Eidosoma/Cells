"""Host-side, right-continuous experiment controls; never physical fluxes."""

from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from cells.definitions.specs import ConfigError, GraphContactChange
from cells.definitions.surface_kinetic_spec import Change as SurfaceKineticChange
from cells.definitions.surface_tissue_spec import SurfaceChange


class SurfaceControl(NamedTuple):
    membrane: object  # [..., membrane_capacity], passive route availability.
    junction: object  # [..., edge_capacity], passive route availability.


class SurfaceKineticControl(NamedTuple):
    membrane: object
    junction: object
    channel: object
    pump: object


def event_index(spec, time, *, change_times=None):
    """The schedule position at `time`: the last change at or before it, a change within the
    clock's same-instant tolerance after it counting as at it (D283's one predicate)."""
    from cells.execution.grid import same_instant

    times = (
        [change.time for change in spec.experiment.changes]
        if change_times is None
        else change_times
    )
    k = bisect_right(times, time)
    while k < len(times) and same_instant(times[k], time):
        k += 1
    return k - 1


def control_values(spec, times):
    from cells.definitions import apical_vertex_spec as apical_vertex

    if isinstance(spec.model, apical_vertex.ApicalVertexModel):
        return apical_vertex.control_values(spec, times)
    from cells.definitions import cell_replacement_spec as replacement
    from cells.definitions import surface_pump_v2_spec as pump_v2
    from cells.definitions import surface_pump_v3_spec as pump_v3
    from cells.definitions import surface_pump_water_spec as pump_water
    from cells.definitions import surface_pump_water_v2_spec as pump_water_v2

    if isinstance(spec.model, pump_water_v2.SurfacePumpRegulatedWaterModel):
        return pump_water_v2.control_values(spec, times)
    if isinstance(spec.model, pump_water.SurfacePumpWaterModel):
        return pump_water.control_values(spec, times)
    if isinstance(spec.model, replacement.CellReplacementModel):
        return replacement.control_values(spec, times)
    from cells.definitions import pump_composite_spec as composite

    if isinstance(spec.model, composite.CompositeModel):
        return composite.control_values(spec, times)
    if isinstance(spec.model, pump_v3.SurfacePumpChannelModel):
        return pump_v3.control_values(spec, times)
    if isinstance(spec.model, pump_v2.SurfacePumpModel):
        return pump_v2.control_values(spec, times)
    changes = spec.experiment.changes
    indices = np.searchsorted([p.time for p in changes], times, side="right") - 1

    def held(name, capacity):
        padded = np.zeros((len(times), capacity), dtype=np.float64)
        if len(times):
            selected = np.asarray(
                [getattr(changes[i], name) for i in indices], dtype=np.float64
            )
            padded[:, : selected.shape[-1]] = selected
        return padded

    x, first = spec.execution, changes[0] if changes else None
    if isinstance(first, SurfaceKineticChange):
        return SurfaceKineticControl(
            held("membrane", x.membrane_capacity),
            held("junction", x.edge_capacity),
            held("channel", x.channel_capacity),
            held("pump", x.membrane_capacity),
        )
    if isinstance(first, SurfaceChange):
        return SurfaceControl(
            held("membrane", x.membrane_capacity), held("junction", x.edge_capacity)
        )
    if isinstance(first, GraphContactChange):
        return held("open_fractions", x.edge_capacity)
    raise ConfigError(f"No control schedule for {type(first).__name__}")


_DEFAULT_CONTROL_VALUES = control_values

# Built-in composite operators whose control_values is provably right-continuous piecewise-constant
# on spec.experiment.changes (cells.operator.neutral_arrival_labels@1 is excluded because derived
# producer window boundaries and arrival_index's same_instant matching read times directly).
_PIECEWISE_OPERATOR_LAWS = frozenset(
    (
        "cells.operator.cell_owned_compartments@1",
        "cells.operator.continuum_field_exchange@1",
        "cells.operator.cytoplasmic_bridge_closure@1",
        "cells.operator.electrode_current_injection@1",
        "cells.operator.ideal_osmosis_linear_compliance_water@1",
        "cells.operator.integer_unit_population@1",
        "cells.operator.isopotential_partition@1",
        "cells.operator.k_anion_symport_mass_action@1",
        "cells.operator.liquid_routing@1",
        "cells.operator.local_species_reactions@1",
        "cells.operator.membrane_entity_state@1",
        "cells.operator.population_unit_turnover@1",
        "cells.operator.restricted_cleft_lumen@1",
        "cells.operator.restricted_cleft_lumen@2",
        "cells.operator.scheduled_bath_composition@1",
        "cells.operator.scheduled_cell_replacement@1",
        "cells.operator.scheduled_cell_replacement@2",
        "cells.operator.scheduled_membrane_insertion@1",
        "cells.operator.scheduled_membrane_insertion@2",
        "cells.operator.scheduled_membrane_trafficking@1",
        "cells.operator.scheduled_species_exchange@1",
        "cells.operator.scheduled_species_turnover@1",
        "cells.operator.site_occupancy@1",
        "cells.operator.site_occupant_replacement@1",
        "cells.operator.species_regulated_availability@1",
        "cells.operator.species_regulated_availability@2",
        "cells.operator.templated_polymerisation@1",
    )
)


@dataclass(frozen=True)
class PiecewiseControlTable:
    """Pre-evaluated change-time controls for O(1)/vectorized per-window indexing."""

    clock: np.ndarray
    clock_tuple: tuple[float, ...]
    base_arrays: tuple[np.ndarray, ...]
    control_type: Any  # NamedTuple subclass, or None for single-ndarray controls.

    @property
    def nbytes(self) -> int:
        return int(self.clock.nbytes + sum(arr.nbytes for arr in self.base_arrays))

    @property
    def row_nbytes(self) -> int:
        n = len(self.clock)
        return int(sum(arr.nbytes // n for arr in self.base_arrays)) if n else 0

    def single_regime_index(self, times) -> int | None:
        """Return the single change index governing all of strictly-increasing `times`, or None."""
        if not len(times):
            return None
        t0 = float(times[0])
        if t0 < self.clock_tuple[0]:
            return None
        idx0 = bisect_right(self.clock_tuple, t0) - 1
        if idx0 == len(self.clock_tuple) - 1 or float(times[-1]) < self.clock_tuple[idx0 + 1]:
            return idx0
        return None

    def constant_padded(self, idx: int, real_steps: int, width: int):
        """Controls for `real_steps` sharing change `idx`, zero-padded to `width`."""
        arrays = []
        if real_steps == width:
            for arr in self.base_arrays:
                out = np.empty((width, *arr.shape[1:]), dtype=arr.dtype)
                out[:] = arr[idx]
                arrays.append(out)
        else:
            for arr in self.base_arrays:
                out = np.zeros((width, *arr.shape[1:]), dtype=arr.dtype)
                out[:real_steps] = arr[idx]
                arrays.append(out)
        return self.control_type(*arrays) if self.control_type is not None else arrays[0]

    def slice_padded(self, times, width: int):
        """Controls for `times`, zero-padded to `width`; returns None if out of clock range."""
        real_steps = len(times)
        if real_steps == 0:
            arrays = [
                np.zeros((width, *arr.shape[1:]), dtype=arr.dtype) for arr in self.base_arrays
            ]
            return self.control_type(*arrays) if self.control_type is not None else arrays[0]
        if float(times[0]) < self.clock_tuple[0]:
            return None
        indices = np.searchsorted(self.clock, times, side="right") - 1
        if real_steps == width:
            arrays = [arr[indices] for arr in self.base_arrays]
        else:
            arrays = []
            for arr in self.base_arrays:
                out = np.zeros((width, *arr.shape[1:]), dtype=arr.dtype)
                out[:real_steps] = arr[indices]
                arrays.append(out)
        return self.control_type(*arrays) if self.control_type is not None else arrays[0]


def _min_control_row_bytes(spec, first_change) -> int:
    """Zero-allocation lower bound on the padded byte size of one control row."""
    from cells.definitions import (
        cell_replacement_spec,
        pump_composite_spec,
        surface_pump_v2_spec,
        surface_pump_v3_spec,
        surface_pump_water_spec,
        surface_pump_water_v2_spec,
    )

    x, model = spec.execution, spec.model
    if isinstance(model, cell_replacement_spec.CellReplacementModel):
        return 8 * (
            3 * x.membrane_capacity + x.edge_capacity + x.channel_capacity + 3 * x.capacity
        )
    if isinstance(
        model,
        (
            pump_composite_spec.CompositeModel,
            surface_pump_v2_spec.SurfacePumpModel,
            surface_pump_v3_spec.SurfacePumpChannelModel,
            surface_pump_water_spec.SurfacePumpWaterModel,
            surface_pump_water_v2_spec.SurfacePumpRegulatedWaterModel,
        ),
    ):
        return 8 * (3 * x.membrane_capacity + x.edge_capacity + x.channel_capacity)
    if isinstance(first_change, SurfaceKineticChange):
        return 8 * (2 * x.membrane_capacity + x.edge_capacity + x.channel_capacity)
    if isinstance(first_change, SurfaceChange):
        return 8 * (x.membrane_capacity + x.edge_capacity)
    if isinstance(first_change, GraphContactChange):
        return 8 * x.edge_capacity
    return 0


def _extract_control_arrays(base, expected_rows: int):
    if isinstance(base, np.ndarray):
        if base.ndim < 1 or base.shape[0] != expected_rows:
            return None, None
        return (base,), None
    if isinstance(base, tuple) and hasattr(base, "_fields"):
        arrays = tuple(np.asarray(v) for v in base)
        if any(arr.ndim < 1 or arr.shape[0] != expected_rows for arr in arrays):
            return None, None
        return arrays, type(base)
    return None, None


def prepare_control_table(spec, *, max_bytes: int | None = None) -> PiecewiseControlTable | None:
    """Build a fail-closed PiecewiseControlTable when `control_values(spec, times)` is provably
    right-continuous piecewise-constant on `spec.experiment.changes` and the padded table fits
    within `max_bytes` (defaulting to `spec.execution.max_trace_bytes`); otherwise return None."""
    if control_values is not _DEFAULT_CONTROL_VALUES:
        return None
    changes = getattr(spec.experiment, "changes", None)
    if not changes:
        return None
    budget = spec.execution.max_trace_bytes if max_bytes is None else max_bytes
    if budget <= 0:
        return None
    n_changes = len(changes)
    # Zero-allocation pre-check before materializing clock or padded control arrays.
    if 8 * n_changes + n_changes * _min_control_row_bytes(spec, changes[0]) > budget:
        return None
    clock_tuple = tuple(float(c.time) for c in changes)
    clock = np.asarray(clock_tuple, dtype=np.float64)
    if len(clock) > 1 and not bool(np.all(clock[1:] > clock[:-1])):
        return None

    from cells.definitions import (
        apical_vertex_spec,
        cell_replacement_spec,
        pump_composite_spec,
        surface_pump_v2_spec,
        surface_pump_v3_spec,
        surface_pump_water_spec,
        surface_pump_water_v2_spec,
    )

    model = spec.model
    if isinstance(model, pump_composite_spec.CompositeModel):
        for op, _, _ in pump_composite_spec.entries(spec):
            cv = getattr(type(op), "control_values", None)
            if (
                op.LAW_ID not in _PIECEWISE_OPERATOR_LAWS
                or "control_values" in op.__dict__
                or cv is None
                or not getattr(cv, "__module__", "").startswith("cells.operators.")
            ):
                return None
    elif not isinstance(
        model,
        (
            apical_vertex_spec.ApicalVertexModel,
            cell_replacement_spec.CellReplacementModel,
            surface_pump_v2_spec.SurfacePumpModel,
            surface_pump_v3_spec.SurfacePumpChannelModel,
            surface_pump_water_spec.SurfacePumpWaterModel,
            surface_pump_water_v2_spec.SurfacePumpRegulatedWaterModel,
        ),
    ):
        first = changes[0]
        if not isinstance(first, (SurfaceKineticChange, SurfaceChange, GraphContactChange)):
            return None

    # Exact 1-row probe before full-clock allocation for multi-change schedules (covers composite,
    # kind, and apical_vertex control fields beyond the capacity lower bound).
    if len(clock) > 1:
        sample_arrays, _ = _extract_control_arrays(control_values(spec, clock[:1]), 1)
        if sample_arrays is None:
            return None
        row_bytes = sum(arr.nbytes for arr in sample_arrays)
        if clock.nbytes + len(clock) * row_bytes > budget:
            return None

    arrays, control_type = _extract_control_arrays(control_values(spec, clock), len(clock))
    if arrays is None:
        return None
    table = PiecewiseControlTable(clock, clock_tuple, arrays, control_type)
    if table.nbytes > budget:
        return None
    return table


def array_signature(value):
    """Exact IEEE-754 byte signature of one host array: ``(dtype.str, shape, bytes)``.

    Distinguishes ``-0.0`` from ``+0.0``, every finite float bit pattern, every ``NaN`` bit
    pattern, shape (including 0-d ``()`` vs 1-d ``(1,)``), and dtype. Never collapses distinct
    bit patterns, and refuses ``dtype=object`` arrays.
    """
    arr = np.asarray(value)
    if arr.dtype.hasobject:
        raise TypeError("array_signature requires a non-object numeric or bool array")
    return (arr.dtype.str, arr.shape, arr.tobytes(order="C"))


def control_slice_signature(control, fields):
    """Exact IEEE-754 byte signature of the named fields of a single control row."""
    return tuple(array_signature(getattr(control, name)) for name in fields)


def unique_control_rows(controls, control_type):
    """Deduplicate stacked schedule control rows by exact IEEE-754 byte signature.

    Each field of ``controls`` is an array with leading axis ``N`` (one entry per change record).
    Preserves first-appearance order (row 0 is always first when ``N > 0``) and returns a list of
    single-row ``control_type`` instances.
    """
    arrays = [np.asarray(v) for v in controls]
    if not arrays:
        return []
    for arr in arrays:
        if arr.dtype.hasobject:
            raise TypeError("unique_control_rows requires non-object numeric or bool arrays")
    n = arrays[0].shape[0]
    if n == 0:
        return []
    buffers = []
    for arr in arrays:
        meta = (arr.dtype.str, arr.shape[1:])
        raw = arr.tobytes(order="C")
        row_bytes = len(raw) // n
        buffers.append((meta, raw, row_bytes))
    seen = set()
    unique = []
    for i in range(n):
        key = tuple(
            meta if rb == 0 else (meta, raw[i * rb : (i + 1) * rb])
            for meta, raw, rb in buffers
        )
        if key not in seen:
            seen.add(key)
            unique.append(control_type(*(arr[i] for arr in arrays)))
    return unique

