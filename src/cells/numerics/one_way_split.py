"""The step rule for one-way amounts, shared by FR-42's labels and FR-50's one-way records.

docs: the FR-49/50/51 design note §2.3 (/mnt/workspaces/Cells/fr49-51-design-20261123/DESIGN.md),
ruled by D327; the registered protocol fr50-one-way-records-v1 §1 (validation/fr50/REGISTRATION.md);
the closing rule since D453 (/mnt/workspaces/Cells/rotor-closure-fix-plan-20261130/PLAN.md §2).

A route's flux is J = J+ - J-, each direction linear in one end's concentration at a fixed voltage.
Over one step:
- **the uncorrected amounts** F_t and B_t are the trapezoid of each direction's fluxes at the step's
  two ends, 0.5 dt (J(start) + J(end)), or under the Euler IMEX `weight` times the start's, its one
  explicit stage's weight dt a[last, 0] >= 0 (`step_one_way_amounts`). ARS(2,2,2)'s explicit
  weights (delta, 1 - delta, 0), delta < 0, would make a stage-weighted amount negative where a flux
  falls by more than 59% within a step, so the stages are not used;
- **the gap** to the booked net, the net record's change over the step: g = net - (F_t - B_t),
  measured before any correction (D327);
- **the closed amounts** (`close_one_way`, D453): the gap goes on the larger uncorrected amount,
  clamped at zero, with any remainder on the other side:
  - where F_t >= B_t: forward max(B_t + net, 0) and backward max(B_t, -net);
  - otherwise: forward max(F_t, net) and backward max(F_t - net, 0).

  So both are >= 0, and forward - backward is the booked net in exact arithmetic: in binary64 to one
  rounding of the larger amount, and exactly where the clamp acts. Where the net agrees in sign with
  F_t - B_t (every step of a held or monotone drive whose gap is below |F_t - B_t|), the smaller
  amount is its own trapezoid bit for bit, and the larger is the smaller plus the net. So the net
  record's rounding, at the net record's own size, lands on the record whose total carries that
  size. The clamp acts only where |g| > max(F_t, B_t), that is where r > 1/2;
- **the relative gap** r = |g| / max(F_t + B_t, |g|), 0 where all three are 0, in [0, 1]
  (`one_way_gap_relative`). r = 1 flags a booked net with no one-way flow.

**Binary64 domain.** The exact-closure, bit-preservation and host-vs-compiled CPU bit-identity
guarantees above hold on finite zero and normal binary64 values whose intermediates stay in that
range (|x| == 0 or |x| >= np.finfo(np.float64).tiny = 2^-1022 ~ 2.225e-308, without overflow).
Compiled XLA:CPU flushes binary64 subnormal inputs and intermediates to zero (FTZ/DAZ) whereas host
NumPy preserves them; on subnormals, compiled `close_one_way` and `one_way_gap_relative` flush
benignly to zero while keeping non-negativity, finiteness and closure under FTZ/DAZ, and any
overflowing intermediate is caught passively by `_record_step` (`ONE_WAY_UNRESOLVED`).

**What the records cannot see.** The larger closed amount never reads its own trapezoid, so a
one-sided error in the larger direction's kernel is restored in both amounts and shows only in the
gap. The rule before D453 had the mirror blind spot, a deflation of either kernel (FR-50's probe A).

**Before D453** the gap went on the side its sign gave: F_t + max(g, 0) and B_t + max(-g, 0)
(FR-42 stage 2, ac9f03e79; D327's ruling 3). Both stayed >= 0, but at a held drive the gap is the
net record's rounding at the net record's size, and that side could be the record 200 to 10^6 times
smaller, whose relative error then grew as S u J/J- (D442's finding; rotary-load-v1's arm 3).

The labels' three copies of this rule (surface_pump_v3.step_transfers and the passive-route and
transporter kinds' label_transfers, the transporter's also serving label_cycles) and the records
(surface_pump_v3.one_way_records and own_one_way_records) call `step_one_way_amounts` and
`close_one_way`, so one rule serves both (D327's ruling 7, D453). Kinds import them through
cells.modules.
"""

from typing import NamedTuple


class OneWaySplit(NamedTuple):
    """One step's one-way amounts, each in the shape of its fluxes."""

    forward: object  # Closed to the net (close_one_way).
    backward: object  # Closed to the net (close_one_way).
    gap: object  # g = net - (F_t - B_t), before the correction.
    forward_uncorrected: object  # F_t.
    backward_uncorrected: object  # B_t.


def trapezoid(start, end, dt):
    """One direction's amount over a step: the trapezoid of its fluxes at the step's two ends."""
    return 0.5 * dt * (start + end)


def step_one_way_amounts(start, end, dt, *, weight=None):
    """(F_t, B_t): the uncorrected amounts of a step whose ends' fluxes are `start` and `end`, each
    (forward, backward); under the Euler IMEX, `weight` times the start's, and `end` is unread."""
    if weight is None:
        return trapezoid(start[0], end[0], dt), trapezoid(start[1], end[1], dt)
    return weight * start[0], weight * start[1]


def close_one_way(forward, backward, net, *, xp):
    """The amounts closed to the booked net (D453; the module docstring): the gap on the larger
    uncorrected amount, clamped at zero, the remainder on the other side. Where the gap is not
    finite (any of the three is NaN or infinite), both amounts are NaN, as both were non-finite
    before D453, so the records' passive semantics keep that step (surface_pump_v3._record_step):
    the branch taken would otherwise skip one input."""
    gap = net - (forward - backward)
    larger = forward >= backward
    finite = xp.isfinite(gap)
    return OneWaySplit(
        xp.where(
            finite,
            xp.where(larger, xp.maximum(backward + net, 0.0), xp.maximum(forward, net)),
            xp.nan,
        ),
        xp.where(
            finite,
            xp.where(larger, xp.maximum(backward, -net), xp.maximum(forward - net, 0.0)),
            xp.nan,
        ),
        gap,
        forward,
        backward,
    )


def one_way_gap_relative(split, *, xp):
    """r = |g| / max(F_t + B_t, |g|), and 0 where F_t, B_t and g are all 0: in [0, 1]."""
    size = xp.abs(split.gap)
    scale = xp.maximum(split.forward_uncorrected + split.backward_uncorrected, size)
    return xp.where(scale > 0, size / xp.where(scale > 0, scale, 1.0), 0.0)
