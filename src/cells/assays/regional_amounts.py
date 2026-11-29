"""Regional amounts as typed values, for passive readers of a run's saved amounts (FR-66).

A value carries its region IDs with its numbers, so a reader compares sequences of IDs and never
trusts an array's positions alone (docs/FLUORESCENCE_READER_DESIGN.md §3, §4.1):
- RegionalAmounts: amounts in fmol at each row and region, [row, region], with the rows' times;
- RegionalState: one amount in fmol per region, [region], such as a prebleach state.

Each keeps read-only float64 copies of its numbers and a nonblank source, which a reader's record
repeats. Amounts are in fmol, as a run saves them, and each value is made in one of three ways:
- **From arrays,** where the region IDs are the caller's word: a reader can only compare the
  declared sequences.
- **From a keyed export** (from_export), such as FR-33's `label_nodes` or `region_rows`: its own
  ID list (`nodes` or `cell_nodes`) and its dictionary, read by key in the list's order, never in
  the dictionary's. JSON written with sorted keys keeps the list and reorders the dictionary. Keys
  that are not the list are refused, naming the missing and the extra IDs.
- **From concentrations** (from_concentrations): mM times the region's volume in pL, converted
  once, when the value is made, each row at its own volume (1 mM x 1 pL = 1 fmol). The volumes
  have the concentrations' shape: one volume per region is refused, never broadcast, so a caller
  with a fixed volume writes it out per row. The source says that the value was converted.

RegionalAmounts.state(t) is the row at the instant t (clock_instants.same_instant), with no
interpolation, refused where no row or two rows hold that instant. It is marked as a reference row
(reference_row_s, the row's time), so a reader's record calls it one from that mark (D430,
Q4 (a)). The mark is a claim about where the numbers came from, so only state(t) sets it. The
constructor refuses it by name, and so does dataclasses.replace of a reference row, which passes
the mark back to the constructor. A state made from numbers is a supplied one, whatever its source
says.

Refused: region IDs that are blank, repeated or none; amounts that are negative, not finite or not
of the declared shape; times that are not finite and strictly increasing; a blank source;
concentrations that are negative or not finite; volumes that are not finite and positive.

Nothing here reads engine state, writes to its inputs or feeds back into a run.
"""

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np

from cells.numerics.clock_instants import same_instant

CONVERTED = "converted once from mM at each row's own volume in pL (1 mM x 1 pL = 1 fmol)"
AMOUNTS, STATE = "The amounts'", "The state's"  # Whose numbers a refusal names.


def checked_region_ids(values, what):
    """The region IDs as a tuple of distinct nonblank strings, in the given order."""
    if isinstance(values, (str, Mapping)):
        raise ValueError(f"{what} are a sequence of region IDs, not {values!r}")
    try:
        ids = tuple(values)
    except TypeError:
        raise ValueError(f"{what} are a sequence of region IDs, not {values!r}") from None
    if not ids:
        raise ValueError(f"{what} name no region")
    for value in ids:
        if not (isinstance(value, str) and value.strip()):
            raise ValueError(f"{what}: a region ID is a nonblank string, not {value!r}")
    repeated = [value for value, count in Counter(ids).items() if count > 1]
    if repeated:
        raise ValueError(f"{what} name a region more than once: {repeated}")
    return ids


def _source(value, whose):
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError(f"{whose} source is a nonblank string, not {value!r}")


def _real(value, what):
    """A float64 array of real numbers: the caller's own array where it is one already."""
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{what} are real numbers, not {array.dtype} values")
    return np.asarray(array, dtype=np.float64)


def _amounts(array, shape, what):
    if array.shape != shape:
        raise ValueError(f"{what} have the shape {array.shape}, not {shape}")
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError(f"{what} are finite and at least 0 fmol")
    return array


def _times(value, what):
    times = _real(value, what)
    if times.ndim != 1 or not len(times):
        raise ValueError(f"{what} are one time per row, with at least one row, not {times.shape}")
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError(f"{what} are finite and strictly increasing, in s")
    return times


def _frozen(array):
    """A read-only float64 copy, so no later write by the caller reaches the value."""
    out = np.array(array, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


def _by_id(ids, mapping, what):
    """A keyed export's values in the order of its own ID list, refused where its keys are not
    that list."""
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{what} maps each ID to its amounts, not {type(mapping).__name__}")
    listed = set(ids)
    missing = [i for i in ids if i not in mapping]
    extra = [key for key in mapping if key not in listed]
    if missing or extra:
        raise ValueError(
            f"{what}'s keys are not its ID list: missing {missing}, extra {extra} (a node outside "
            "the measurement is a region at fraction 0)"
        )
    return [mapping[i] for i in ids]


def _fmol(concentrations_mM, volumes_pL):
    """The one conversion: mM x pL = fmol, element by element, into a new array."""
    return concentrations_mM * volumes_pL


def _converted(concentrations_mM, volumes_pL, whose):
    c, v = (
        _real(concentrations_mM, f"{whose} concentrations"),
        _real(volumes_pL, f"{whose} volumes"),
    )
    if c.shape != v.shape:
        raise ValueError(
            f"{whose} concentrations {c.shape} and volumes {v.shape} differ in shape: each "
            "concentration is converted at its own row's volume, and one volume per region is "
            "never broadcast"
        )
    if not np.all(np.isfinite(c)) or np.any(c < 0):
        raise ValueError(f"{whose} concentrations are finite and at least 0 mM")
    if not np.all(np.isfinite(v)) or np.any(v <= 0):
        raise ValueError(f"{whose} volumes are finite and positive, in pL")
    return _fmol(c, v)


@dataclass(frozen=True, eq=False)
class RegionalAmounts:
    """Amounts in fmol at each row and region, [row, region], with the rows' times in s, the
    region IDs in their order and a nonblank source (module docstring)."""

    region_ids: tuple
    times_s: np.ndarray
    amounts_fmol: np.ndarray
    source: str

    def __post_init__(self):
        ids = checked_region_ids(self.region_ids, "The amounts' region IDs")
        times = _times(self.times_s, "The amounts' times")
        amounts = _amounts(_real(self.amounts_fmol, "The amounts"), (len(times), len(ids)),
                           "The amounts [row, region]")  # fmt: skip
        object.__setattr__(self, "region_ids", ids)
        object.__setattr__(self, "times_s", _frozen(times))
        object.__setattr__(self, "amounts_fmol", _frozen(amounts))
        object.__setattr__(self, "source", _source(self.source, AMOUNTS))

    @classmethod
    def from_export(cls, ids, times_s, amounts_by_id, source):
        """A keyed export: its own ID list, its times and its dictionary {ID: [one amount per
        time]} in fmol, read by key in the list's order (FR-33's `nodes` or `cell_nodes`, its
        `times` and its `node_fmol`)."""
        ids = checked_region_ids(ids, "The export's IDs")
        times = _times(times_s, "The export's times")
        columns = [_real(v, f"The export's amounts of {i!r}") for i, v in
                   zip(ids, _by_id(ids, amounts_by_id, "The export"), strict=True)]  # fmt: skip
        for i, column in zip(ids, columns, strict=True):
            if column.shape != times.shape:
                raise ValueError(
                    f"The export's amounts of {i!r} are one per time, {len(times)}, not "
                    f"{column.shape}"
                )
        return cls(ids, times, np.stack(columns, axis=1), source)

    @classmethod
    def from_concentrations(cls, region_ids, times_s, concentrations_mM, volumes_pL, source):
        """Concentrations in mM [row, region], each converted once at its own row's volume in pL,
        [row, region] (module docstring)."""
        amounts = _converted(concentrations_mM, volumes_pL, AMOUNTS)
        return cls(region_ids, times_s, amounts, f"{_source(source, AMOUNTS)}; {CONVERTED}")

    def state(self, time_s):
        """The row at the instant time_s, as a RegionalState marked as a reference row."""
        if isinstance(time_s, bool) or not isinstance(time_s, Real) or not math.isfinite(time_s):
            raise ValueError(f"A row's time is a finite real number of s, not {time_s!r}")
        rows = [k for k, t in enumerate(self.times_s.tolist()) if same_instant(t, float(time_s))]
        if not rows:
            raise ValueError(
                f"No row of the amounts is at t = {time_s!r} s (their rows run from "
                f"{float(self.times_s[0])!r} to {float(self.times_s[-1])!r} s); a row is never "
                "interpolated"
            )
        if len(rows) > 1:
            raise ValueError(f"Rows {rows} of the amounts are all at the instant t = {time_s!r} s")
        (k,) = rows
        t = float(self.times_s[k])
        row = RegionalState(self.region_ids, self.amounts_fmol[k], f"the row at t = {t!r} s of: "
                            f"{self.source}")  # fmt: skip
        object.__setattr__(row, "reference_row_s", t)  # The mark, which only this method sets.
        return row


def _refuse_mark(row):
    """Refuse a reference-row mark given to the constructor: only RegionalAmounts.state sets it."""
    if row is not None:
        raise ValueError(
            f"reference_row_s ({row!r}) is set only by RegionalAmounts.state(t), which takes the "
            "row from the amounts: a state made from numbers is a supplied one (D430, Q4 (a))"
        )


@dataclass(frozen=True, eq=False)
class RegionalState:
    """One amount in fmol per region, [region], with the region IDs in their order and a nonblank
    source; reference_row_s is the time of the row it was taken from, which only
    RegionalAmounts.state sets, and None for a supplied state (module docstring)."""

    region_ids: tuple
    amounts_fmol: np.ndarray
    source: str
    reference_row_s: float | None = None

    def __post_init__(self):
        ids = checked_region_ids(self.region_ids, "The state's region IDs")
        amounts = _amounts(_real(self.amounts_fmol, "The state's amounts"), (len(ids),),
                           "The state's amounts [region]")  # fmt: skip
        _refuse_mark(self.reference_row_s)
        object.__setattr__(self, "region_ids", ids)
        object.__setattr__(self, "amounts_fmol", _frozen(amounts))
        object.__setattr__(self, "source", _source(self.source, STATE))

    @classmethod
    def from_export(cls, ids, amounts_by_id, source):
        """A keyed state: its own ID list and its dictionary {ID: amount} in fmol, read by key in
        the list's order."""
        ids = checked_region_ids(ids, "The export's IDs")
        return cls(ids, _real(_by_id(ids, amounts_by_id, "The export"), "The export's amounts"),
                   source)  # fmt: skip

    @classmethod
    def from_concentrations(cls, region_ids, concentrations_mM, volumes_pL, source):
        """Concentrations in mM [region], each converted once at its region's volume in pL."""
        amounts = _converted(concentrations_mM, volumes_pL, STATE)
        return cls(region_ids, amounts, f"{_source(source, STATE)}; {CONVERTED}")
