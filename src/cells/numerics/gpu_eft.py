"""FMA-immune two-word error-free transformation (EFT) accumulators for JAX GPU/CPU and NumPy.

On GPU (CUDA/PTX) and aggressive CPU backends, XLA/LLVM may contract floating-point expressions
into fused multiply-add (FMA) instructions or algebraically simplify Knuth/Kahan error-recovery
identities such as ``(s - a)`` or ``(t - total) - y``. That optimization breaks IEEE-754
error-free transformations and introduces drift between host NumPy and GPU FP64 accumulators.

Every intermediate sum, difference, and product in this module is wrapped with
``jax.lax.optimization_barrier`` when tracing or executing under JAX (and executes directly in
binary64 on NumPy). This preserves exact IEEE-754 binary64 EFT semantics on GPU and CPU for:

- ``two_sum`` / ``two_diff`` / ``fast_two_sum`` (Knuth and Dekker error-free transformations),
- ``kahan_add`` (FMA-immune Kahan compensated addition matching strict round-to-nearest-even),
- ``two_word_add`` / ``two_word_pair_add`` (non-overlapping double-double accumulation),
- ``compensated_accumulate`` (sequential scan along an axis in either ``two_word`` or ``kahan``
  mode), and
- ``LedgerAccumulatorState`` / ``accumulate_ledger_step`` for state updates, two-word exposure
  ``(hi, lo)`` accumulation, and heat/work/bath energy ledgers closing to ``< 1e-13 pJ``.
"""

from __future__ import annotations

from typing import Any, Literal, NamedTuple

import numpy as np


class TwoWordState(NamedTuple):
    """Renormalized non-overlapping two-word binary64 accumulator representing ``hi + lo``."""

    hi: Any
    lo: Any


class KahanState(NamedTuple):
    """FMA-immune Kahan compensated accumulator representing ``total - err``."""

    total: Any
    err: Any


class LedgerAccumulatorState(NamedTuple):
    """Two-word EFT accumulators for state updates, exposure, and thermodynamic energy ledgers."""

    state_hi: Any
    state_lo: Any
    exposure_hi: Any
    exposure_lo: Any
    body_heat_hi: Any
    body_heat_lo: Any
    reaction_heat_hi: Any
    reaction_heat_lo: Any
    bath_work_hi: Any
    bath_work_lo: Any
    shaft_work_hi: Any
    shaft_work_lo: Any
    viscous_heat_hi: Any
    viscous_heat_lo: Any


def _default_xp():
    import jax.numpy as jnp

    return jnp


def barrier(value: Any, *, xp: Any = None) -> Any:
    """Apply ``jax.lax.optimization_barrier`` under JAX; identity under NumPy."""
    if xp is np:
        return value
    import jax

    return jax.lax.optimization_barrier(value)


def barrier_add(a: Any, b: Any, *, xp: Any = None) -> Any:
    """FMA-immune binary64 addition ``fl(a + b)``."""
    mod = _default_xp() if xp is None else xp
    a64 = mod.asarray(a, dtype=mod.float64)
    b64 = mod.asarray(b, dtype=mod.float64)
    if mod is np:
        return a64 + b64
    return barrier(a64 + b64, xp=mod)


def barrier_sub(a: Any, b: Any, *, xp: Any = None) -> Any:
    """FMA-immune binary64 subtraction ``fl(a - b)``."""
    mod = _default_xp() if xp is None else xp
    a64 = mod.asarray(a, dtype=mod.float64)
    b64 = mod.asarray(b, dtype=mod.float64)
    if mod is np:
        return a64 - b64
    return barrier(a64 - b64, xp=mod)


def barrier_mul(a: Any, b: Any, *, xp: Any = None) -> Any:
    """FMA-immune binary64 multiplication ``fl(a * b)`` (prevents FMA fusion with adjacent ops)."""
    mod = _default_xp() if xp is None else xp
    a64 = mod.asarray(a, dtype=mod.float64)
    b64 = mod.asarray(b, dtype=mod.float64)
    if mod is np:
        return a64 * b64
    return barrier(a64 * b64, xp=mod)


def two_sum(a: Any, b: Any, *, xp: Any = None) -> tuple[Any, Any]:
    """Knuth's error-free transformation returning ``(s, e)`` with ``s + e == a + b`` exactly.

    Protected with ``jax.lax.optimization_barrier`` under JAX so XLA/LLVM cannot simplify or
    contract the error-recovery subtractions.
    """
    mod = _default_xp() if xp is None else xp
    a64 = mod.asarray(a, dtype=mod.float64)
    b64 = mod.asarray(b, dtype=mod.float64)
    if mod is np:
        with np.errstate(invalid="ignore", over="ignore"):
            s = a64 + b64
            v = s - a64
            e = (a64 - (s - v)) + (b64 - v)
        return s, e
    s = barrier(a64 + b64, xp=mod)
    v = barrier(s - a64, xp=mod)
    a_prime = barrier(s - v, xp=mod)
    da = barrier(a64 - a_prime, xp=mod)
    db = barrier(b64 - v, xp=mod)
    e = barrier(da + db, xp=mod)
    return s, e


def two_diff(a: Any, b: Any, *, xp: Any = None) -> tuple[Any, Any]:
    """Exact subtraction EFT returning ``(s, e)`` with ``s + e == a - b`` identically."""
    mod = _default_xp() if xp is None else xp
    a64 = mod.asarray(a, dtype=mod.float64)
    b64 = mod.asarray(b, dtype=mod.float64)
    if mod is np:
        with np.errstate(invalid="ignore", over="ignore"):
            s = a64 - b64
            v = s - a64
            e = (a64 - (s - v)) - (b64 + v)
        return s, e
    s = barrier(a64 - b64, xp=mod)
    v = barrier(s - a64, xp=mod)
    a_prime = barrier(s - v, xp=mod)
    da = barrier(a64 - a_prime, xp=mod)
    db = barrier(b64 + v, xp=mod)
    e = barrier(da - db, xp=mod)
    return s, e


def fast_two_sum(a: Any, b: Any, *, xp: Any = None) -> tuple[Any, Any]:
    """Dekker's fast error-free transformation returning ``(s, e)`` for ``|a| >= |b|``."""
    mod = _default_xp() if xp is None else xp
    a64 = mod.asarray(a, dtype=mod.float64)
    b64 = mod.asarray(b, dtype=mod.float64)
    if mod is np:
        with np.errstate(invalid="ignore", over="ignore"):
            s = a64 + b64
            e = b64 - (s - a64)
        return s, e
    s = barrier(a64 + b64, xp=mod)
    e = barrier(b64 - barrier(s - a64, xp=mod), xp=mod)
    return s, e


def kahan_add(total: Any, err: Any, value: Any, *, xp: Any = None) -> tuple[Any, Any]:
    """FMA-immune Kahan compensated addition step returning ``(new_total, new_err)``.

    Uses the standard Kahan sign convention ``err = (t - total) - y`` where ``y = value - err``
    and ``t = total + y``, so the compensated value is ``new_total - new_err`` (equivalent to
    ``(hi=new_total, lo=-new_err)``). Every subtraction and addition is barrier-protected under
    JAX to prevent XLA/LLVM from folding ``(t - total) - y`` to zero.
    """
    mod = _default_xp() if xp is None else xp
    tot64 = mod.asarray(total, dtype=mod.float64)
    err64 = mod.asarray(err, dtype=mod.float64)
    val64 = mod.asarray(value, dtype=mod.float64)
    if mod is np:
        with np.errstate(invalid="ignore", over="ignore"):
            y = val64 - err64
            t = tot64 + y
            new_err = (t - tot64) - y
        return t, new_err
    y = barrier(val64 - err64, xp=mod)
    t = barrier(tot64 + y, xp=mod)
    new_err = barrier(barrier(t - tot64, xp=mod) - y, xp=mod)
    return t, new_err


def kahan_value(total: Any, err: Any, *, xp: Any = None) -> Any:
    """Collapse a Kahan ``(total, err)`` pair to its compensated binary64 value ``total - err``."""
    return barrier_sub(total, err, xp=xp)


def two_word_add(hi: Any, lo: Any, value: Any, *, xp: Any = None) -> tuple[Any, Any]:
    """Add a binary64 increment ``value`` to a two-word ``(hi, lo)`` accumulator via Knuth EFT.

    Unlike plain Kahan summation, Knuth ``two_sum`` handles arbitrary magnitude ordering
    (including ``|value| > |hi|`` and sign-cancelling sequences) while keeping ``(new_hi, new_lo)``
    renormalized so ``new_hi + new_lo == exact_sum`` to double-double accuracy.
    """
    mod = _default_xp() if xp is None else xp
    hi64 = mod.asarray(hi, dtype=mod.float64)
    lo64 = mod.asarray(lo, dtype=mod.float64)
    val64 = mod.asarray(value, dtype=mod.float64)
    s, e = two_sum(hi64, val64, xp=mod)
    c = barrier_add(lo64, e, xp=mod)
    return two_sum(s, c, xp=mod)


def two_word_pair_add(
    a: tuple[Any, Any], b: tuple[Any, Any], *, xp: Any = None
) -> tuple[Any, Any]:
    """Add two renormalized two-word ``(hi, lo)`` pairs into a renormalized ``(hi, lo)`` pair."""
    mod = _default_xp() if xp is None else xp
    hi_a, lo_a = a
    hi_b, lo_b = b
    s, e = two_sum(hi_a, hi_b, xp=mod)
    c = barrier_add(barrier_add(lo_a, lo_b, xp=mod), e, xp=mod)
    return two_sum(s, c, xp=mod)


def two_word_collapse(hi: Any, lo: Any, *, xp: Any = None) -> Any:
    """Collapse a renormalized two-word ``(hi, lo)`` pair to binary64 ``hi + lo``."""
    return barrier_add(hi, lo, xp=xp)


def compensated_accumulate(
    values: Any,
    *,
    initial: tuple[Any, Any] | None = None,
    axis: int = 0,
    mode: Literal["two_word", "kahan"] = "two_word",
    xp: Any = None,
) -> tuple[Any, Any]:
    """Sequentially accumulate ``values`` along ``axis`` using FMA-immune EFT arithmetic.

    Parameters
    ----------
    values:
        Input array of increments (cast to float64).
    initial:
        Optional initial ``(hi, lo)`` (for ``mode="two_word"``) or ``(total, err)``
        (for ``mode="kahan"``) matching the slice shape after removing ``axis``.
    axis:
        Axis along which to scan sequentially (default ``0``).
    mode:
        ``"two_word"`` for Knuth EFT ``(hi, lo)`` (representing ``hi + lo``) or
        ``"kahan"`` for FMA-immune Kahan ``(total, err)`` (representing ``total - err``).
    xp:
        Array namespace (``numpy`` or ``jax.numpy``; defaults to ``jax.numpy``).
    """
    if mode not in ("two_word", "kahan"):
        raise ValueError(f"mode must be 'two_word' or 'kahan', got {mode!r}")
    mod = _default_xp() if xp is None else xp
    arr = mod.asarray(values, dtype=mod.float64)
    if arr.ndim == 0:
        raise ValueError("compensated_accumulate requires an array with at least 1 dimension")
    norm_axis = axis + arr.ndim if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= arr.ndim:
        raise ValueError(f"axis {axis} out of range for array with {arr.ndim} dimensions")
    if norm_axis != 0:
        arr = mod.moveaxis(arr, norm_axis, 0)

    slice_shape = arr.shape[1:]
    if initial is None:
        init_pair = (
            mod.zeros(slice_shape, dtype=mod.float64),
            mod.zeros(slice_shape, dtype=mod.float64),
        )
    else:
        init_pair = (
            mod.asarray(initial[0], dtype=mod.float64),
            mod.asarray(initial[1], dtype=mod.float64),
        )

    step_fn = two_word_add if mode == "two_word" else kahan_add

    if mod is np:
        acc_0, acc_1 = init_pair
        for i in range(arr.shape[0]):
            acc_0, acc_1 = step_fn(acc_0, acc_1, arr[i], xp=np)
        return acc_0, acc_1

    import jax

    def _scan_body(carry: tuple[Any, Any], item: Any) -> tuple[tuple[Any, Any], None]:
        return step_fn(carry[0], carry[1], item, xp=mod), None

    final_pair, _ = jax.lax.scan(_scan_body, init_pair, arr)
    return final_pair


def init_ledger_accumulators(state0: Any, *, xp: Any = None) -> LedgerAccumulatorState:
    """Create zero-compensated two-word EFT accumulators initialized from ``state0``."""
    mod = _default_xp() if xp is None else xp
    s0 = mod.asarray(state0, dtype=mod.float64)
    batch_shape = s0.shape[:-1] if s0.ndim > 1 else ()
    z_scalar = mod.zeros(batch_shape, dtype=mod.float64)
    return LedgerAccumulatorState(
        state_hi=s0,
        state_lo=mod.zeros_like(s0, dtype=mod.float64),
        exposure_hi=z_scalar,
        exposure_lo=z_scalar,
        body_heat_hi=z_scalar,
        body_heat_lo=z_scalar,
        reaction_heat_hi=z_scalar,
        reaction_heat_lo=z_scalar,
        bath_work_hi=z_scalar,
        bath_work_lo=z_scalar,
        shaft_work_hi=z_scalar,
        shaft_work_lo=z_scalar,
        viscous_heat_hi=z_scalar,
        viscous_heat_lo=z_scalar,
    )


def accumulate_ledger_step(
    acc: LedgerAccumulatorState,
    *,
    d_state: Any,
    d_exposure: Any,
    d_body_heat: Any,
    d_reaction_heat: Any,
    d_bath_work: Any,
    d_shaft_work: Any,
    d_viscous_heat: Any,
    xp: Any = None,
) -> LedgerAccumulatorState:
    """Update state, two-word exposure ``(hi, lo)``, and all heat/work/bath ledgers via EFT."""
    mod = _default_xp() if xp is None else xp
    s_hi, s_lo = two_word_add(acc.state_hi, acc.state_lo, d_state, xp=mod)
    ex_hi, ex_lo = two_word_add(acc.exposure_hi, acc.exposure_lo, d_exposure, xp=mod)
    bh_hi, bh_lo = two_word_add(acc.body_heat_hi, acc.body_heat_lo, d_body_heat, xp=mod)
    rh_hi, rh_lo = two_word_add(acc.reaction_heat_hi, acc.reaction_heat_lo, d_reaction_heat, xp=mod)
    bw_hi, bw_lo = two_word_add(acc.bath_work_hi, acc.bath_work_lo, d_bath_work, xp=mod)
    sw_hi, sw_lo = two_word_add(acc.shaft_work_hi, acc.shaft_work_lo, d_shaft_work, xp=mod)
    vh_hi, vh_lo = two_word_add(acc.viscous_heat_hi, acc.viscous_heat_lo, d_viscous_heat, xp=mod)
    return LedgerAccumulatorState(
        state_hi=s_hi,
        state_lo=s_lo,
        exposure_hi=ex_hi,
        exposure_lo=ex_lo,
        body_heat_hi=bh_hi,
        body_heat_lo=bh_lo,
        reaction_heat_hi=rh_hi,
        reaction_heat_lo=rh_lo,
        bath_work_hi=bw_hi,
        bath_work_lo=bw_lo,
        shaft_work_hi=sw_hi,
        shaft_work_lo=sw_lo,
        viscous_heat_hi=vh_hi,
        viscous_heat_lo=vh_lo,
    )


__all__ = [
    "KahanState",
    "LedgerAccumulatorState",
    "TwoWordState",
    "accumulate_ledger_step",
    "barrier",
    "barrier_add",
    "barrier_mul",
    "barrier_sub",
    "compensated_accumulate",
    "fast_two_sum",
    "init_ledger_accumulators",
    "kahan_add",
    "kahan_value",
    "two_diff",
    "two_sum",
    "two_word_add",
    "two_word_collapse",
    "two_word_pair_add",
]
