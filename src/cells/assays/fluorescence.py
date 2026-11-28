"""A passive fluorescence reader over regional amounts (FR-66; docs/FLUORESCENCE_READER_DESIGN.md).

Imaging reads a labelled amount through a microscope's collection, region by region, against a
prebleach state, and several masks may read one trajectory. CollectionMasks holds one collection
fraction in [0, 1] per region for each named mask. Its read gives, for each mask and row:
- the weighted bright amount, the signal sum_r w_r a_r, in fmol;
- the weighted prebleach amount, sum_r w_r p_r, in fmol;
- their ratio (0.625, not 62.5).

**What it reads.** Only typed values (cells.assays.regional_amounts): RegionalAmounts for the
trajectory and a RegionalState for the prebleach state, so an array without its region IDs is
refused. Amounts are read in fmol as given: concentrations are converted once, when a value is
made, and read never converts.

**Region order.** The masks', the amounts' and the prebleach state's region IDs must be equal as
sequences. The reader compares them and never reorders, so equal sets in another order are
refused too. A refusal names the input, the first index that differs and both IDs.

**The prebleach state** is a required keyword with no default, so none is taken from the
trajectory. The caller may name a row of a run, this one's or another's (RegionalAmounts.state):
the record then calls it a reference row, from the state's own mark, never a prebleach
measurement (D430, Q4 (a)). A light-off trajectory starts from shares already bleached, so its
first row is no prebleach state (docs/LABELLED_PROTEIN_READOUTS.md: the engine has no bleach).

**The floor** (D430, Q3 (b), Q5 (a)). A mask whose prebleach signal is at or below floor_fmol,
which the caller declares and which is 0 by default, refuses the whole call before any row is
read, and the refusal names every such mask. With the default this is FR-66's refusal of a zero
selected prebleach signal. An empty region need not hold exactly zero: FR-33's first test starts
its receiver at a 1e-9 fmol trace, against which 0.16 fmol later reads about 1.6e8. A ratio above
1 is not refused, since bright material can flow in or be made.

**Finite readings only.** A reading that is not finite is refused, never recorded: the whole call,
naming each such mask and what of it is not finite (its signal, its prebleach signal or its ratio).
A positive prebleach signal that is too small for its ratio passes the default floor of 0: a
subnormal 5e-324 fmol makes the ratio inf. A sum beyond the float range is inf too.

**Arithmetic.** Each weighted sum is math.fsum of the products, so the regions' order cannot
change it. No term is negative, so nothing cancels, and each ratio is within 5 u (u = 2^-53) of
the exact one.

**The record** (read's result) holds plain floats, strings, tuples and dictionaries: the region
IDs, the times, both sources, the prebleach state's kind and row, the floor, what is not modelled
(NOT_MODELLED) and, per mask, its fractions, signals, prebleach signal and ratios. Nothing is
claimed about agreement with a measured trace, a scale from fmol to counts, or whether a mask or
the prebleach state is right: those are the caller's inputs.

The reader reads no engine state, writes to no input and feeds nothing back into a run.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType

import numpy as np

from cells.assays.regional_amounts import RegionalAmounts, RegionalState, checked_region_ids

NOT_MODELLED = (
    "bleaching, during or before the trajectory",
    "the point spread",
    "a background",
    "detector gain, noise and saturation",
    "quenching, maturation and spectral overlap",
    "exposure time: each row is an instant",
    "brightness per molecule: every bright molecule is equally bright",
    "a mask that moves: the fractions are fixed in time",
)
REFERENCE_ROW, SUPPLIED = "reference row", "supplied state"  # The prebleach state's kinds.


def _fraction(value, mask, region):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(
            f"Mask {mask!r}: the fraction at region {region!r} is a finite real number in "
            f"[0, 1], not {value!r}"
        )
    return float(value)


def _floor(value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(
            f"The prebleach floor is a finite number of fmol, at least 0, not {value!r}"
        )
    return float(value)


def _check_order(whose, ids, reference):
    """Refuse region IDs that are not the amounts' as a sequence: the reader never reorders."""
    if ids == reference:
        return
    pairs = enumerate(zip(ids, reference, strict=False))  # Unequal lengths are refused below.
    k = next((i for i, (a, b) in pairs if a != b), min(len(ids), len(reference)))
    have = ids[k] if k < len(ids) else None
    want = reference[k] if k < len(reference) else None
    same = " (the same regions in another order)" if sorted(ids) == sorted(reference) else ""
    raise ValueError(
        f"{whose} region IDs differ from the amounts' at index {k}: {have!r}, where the amounts "
        f"have {want!r}{same}. The reader compares the sequences and never reorders"
    )


def _weighted(fractions, amounts):
    """sum_r w_r a_r as math.fsum of the products: exactly rounded, whatever the regions' order.
    No term is negative, so a sum beyond the float range is inf (fsum raises instead), which read
    refuses."""
    try:
        return math.fsum(w * float(a) for w, a in zip(fractions, amounts, strict=True))
    except OverflowError:
        return math.inf


def _mask_reading(fractions, rows, prebleach):
    """One mask's (signals [row], prebleach signal, ratios [row]): sum_r w_r a_r at each row,
    sum_r w_r p_r, and their ratio."""
    pre = _weighted(fractions, prebleach)
    signals = tuple(_weighted(fractions, row) for row in rows)
    return signals, pre, tuple(s / pre for s in signals)


def _non_finite(times, signals, prebleach, ratios):
    """What of one mask's reading is not finite, in words: none for a finite reading."""
    out = [] if math.isfinite(prebleach) else [f"its prebleach signal is {prebleach!r} fmol"]
    for name, values in (("signal", signals), ("ratio", ratios)):
        bad = [(t, v) for t, v in zip(times, values, strict=True) if not math.isfinite(v)]
        if bad:
            out.append(f"its {name} is {bad[0][1]!r} at {len(bad)} of {len(times)} rows, the "
                       f"first at t = {bad[0][0]!r} s")  # fmt: skip
    return out


@dataclass(frozen=True, eq=False)
class CollectionMasks:
    """Named masks over ordered regions: {mask ID: one collection fraction in [0, 1] per region,
    in the region IDs' order} (module docstring)."""

    region_ids: tuple
    fractions: Mapping

    def __post_init__(self):
        ids = checked_region_ids(self.region_ids, "The masks' region IDs")
        if not isinstance(self.fractions, Mapping) or not self.fractions:
            raise ValueError(
                "The masks are a mapping {mask ID: one fraction per region}, with at least one "
                f"mask, not {self.fractions!r}"
            )
        masks = {}
        for mask, values in self.fractions.items():
            if not (isinstance(mask, str) and mask.strip()):
                raise ValueError(f"A mask ID is a nonblank string, not {mask!r}")
            if isinstance(values, (str, Mapping)) or not hasattr(values, "__iter__"):
                raise ValueError(f"Mask {mask!r} is a sequence of fractions, not {values!r}")
            values = tuple(values)
            if len(values) != len(ids):
                raise ValueError(
                    f"Mask {mask!r} gives {len(values)} fractions for {len(ids)} regions"
                )
            masks[mask] = tuple(_fraction(v, mask, r) for v, r in zip(values, ids, strict=True))
        object.__setattr__(self, "region_ids", ids)
        object.__setattr__(self, "fractions", MappingProxyType(masks))

    def read(self, amounts, *, prebleach, floor_fmol=0.0):
        """Every mask's signals, prebleach signal and ratios over `amounts` (RegionalAmounts)
        against `prebleach` (a RegionalState), refused where a mask's prebleach signal is at or
        below floor_fmol (module docstring)."""
        if not isinstance(amounts, RegionalAmounts):
            raise ValueError(
                "The reader reads RegionalAmounts (cells.assays.regional_amounts), whose region "
                f"IDs travel with the numbers, not {type(amounts).__name__}"
            )
        if not isinstance(prebleach, RegionalState):
            raise ValueError(
                "The prebleach state is a RegionalState (cells.assays.regional_amounts), not "
                f"{type(prebleach).__name__}"
            )
        floor = _floor(floor_fmol)
        _check_order("The masks'", self.region_ids, amounts.region_ids)
        _check_order("The prebleach state's", prebleach.region_ids, amounts.region_ids)
        before = prebleach.amounts_fmol
        selected = {m: _weighted(w, before) for m, w in self.fractions.items()}
        low = {m: signal for m, signal in selected.items() if signal <= floor}
        if low:
            named = ", ".join(f"{m!r} ({signal!r} fmol)" for m, signal in low.items())
            raise ValueError(
                f"The prebleach signal is at or below the floor of {floor!r} fmol for {named}. "
                "The call is refused, and no mask is read (FR-66: a zero selected prebleach "
                "signal; D430: the floor is the caller's, 0 by default)"
            )
        masks, unfinite, times = {}, {}, tuple(amounts.times_s.tolist())
        for mask, fractions in self.fractions.items():
            signals, pre, ratios = _mask_reading(fractions, amounts.amounts_fmol, before)
            masks[mask] = dict(fractions=fractions, weighted_bright_fmol=signals,
                               weighted_prebleach_fmol=pre, ratio=ratios)  # fmt: skip
            problems = _non_finite(times, signals, pre, ratios)
            if problems:
                unfinite[mask] = problems
        if unfinite:
            named = "; ".join(f"{m!r}: {', '.join(found)}" for m, found in unfinite.items())
            raise ValueError(
                f"The reading is not finite for {named}. The call is refused, and no mask is "
                f"read: a prebleach signal this near 0 makes a ratio infinite under the floor of "
                f"{floor!r} fmol, which the caller may raise, and a sum beyond the float range is "
                "infinite"
            )
        row = prebleach.reference_row_s
        return dict(
            region_ids=amounts.region_ids,
            times_s=times,
            amounts_source=amounts.source,
            prebleach_source=prebleach.source,
            prebleach_kind=SUPPLIED if row is None else REFERENCE_ROW,
            prebleach_row_s=row,
            prebleach_floor_fmol=floor,
            not_modelled=NOT_MODELLED,
            masks=masks,
        )
