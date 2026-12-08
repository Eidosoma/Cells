"""Host-side, right-continuous experiment controls; never physical fluxes."""

from bisect import bisect_right
from typing import NamedTuple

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


def event_index(spec, time):
    """The schedule position at `time`: the last change at or before it, a change within the
    clock's same-instant tolerance after it counting as at it (D283's one predicate)."""
    from cells.execution.grid import same_instant

    times = [change.time for change in spec.experiment.changes]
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
        values = np.asarray([getattr(p, name) for p in changes], dtype=np.float64)
        padded = np.zeros((len(times), capacity))
        padded[:, : values.shape[-1]] = values[indices]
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

