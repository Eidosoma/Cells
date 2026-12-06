"""Compensated fixed-tree summation for global material conservation ledgers.

A global conservation residual sums many node increments and external source/sink
terms that cancel to near zero. Standard backend reductions (NumPy pairwise AVX,
XLA CPU SIMD, and XLA GPU warp/block reductions) reduce in different orders and
accumulate O(sqrt(N) * eps) rounding noise. On large tissues (for example 625+ cells
at bare material atol 1e-20 fmol, D336), that rounding noise produces both
device-vs-host spread above the guard band and eventual host false refusals.

This module implements an exact Knuth TwoSum fixed-depth O(log2 N) binary tree
reduction returning a renormalized compensated pair (s, c), plus chained pair
addition across multiple terms (intracellular, extracellular, reservoir supply,
and operator/kind material sources). Every operation is an IEEE-754 binary64
addition or subtraction protected by jax.lax.optimization_barrier on the device
so XLA cannot contract or algebraically fold TwoSum error terms. Consequently:

- host NumPy, XLA CPU, and XLA GPU (scalar scan and vmapped cohorts) execute
  the exact same reduction tree and agree bit for bit;
- rounding error scales as O(log2(N) * eps^2) rather than O(sqrt(N) * eps);
- chaining (s, c) across cancelling arrays (such as cell increments and local
  reaction terms) preserves double-double precision until final collapse.

All helpers in this module sum strictly over entity axes (never the species axis).
"""

import numpy as np

TOTAL_PAIR_KEY = "_total_pair"


def _barrier(value, xp):
    """jax.lax.optimization_barrier on the device; the identity on the host."""
    if xp is np:
        return value
    import jax

    return jax.lax.optimization_barrier(value)


def two_sum(a, b, *, xp):
    """Knuth's error-free transformation (s, e) with s + e == a + b for finite binary64."""
    if xp is np:
        with np.errstate(invalid="ignore", over="ignore"):
            s = a + b
            v = s - a
            e = (a - (s - v)) + (b - v)
        return s, e
    s = _barrier(a + b, xp)
    v = _barrier(s - a, xp)
    e = _barrier(a - _barrier(s - v, xp), xp) + _barrier(b - v, xp)
    return s, e


def pair_add(a, b, *, xp):
    """Add two compensated (s, c) pairs into a renormalized compensated (s, c) pair."""
    sa, ca = a
    sb, cb = b
    s, e = two_sum(sa, sb, xp=xp)
    c = _barrier(ca + cb, xp) + e
    return two_sum(s, c, xp=xp)


def compensated_axis_pair(values, *, axis=1, xp):
    """Fixed-depth O(log2 N) binary TwoSum tree reduction over one entity axis.

    Returns a renormalized compensated pair (s, c) with `axis` removed.
    """
    arr = xp.asarray(values, dtype=xp.float64)
    norm_axis = axis + arr.ndim if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= arr.ndim:
        raise ValueError(f"axis {axis} out of range for array with {arr.ndim} dimensions")
    if norm_axis != arr.ndim - 1:
        arr = xp.moveaxis(arr, norm_axis, -1)
    n = arr.shape[-1]
    if n == 0:
        z = xp.zeros(arr.shape[:-1], dtype=arr.dtype)
        return z, z
    if n == 1:
        s0 = arr[..., 0]
        return s0, xp.zeros_like(s0)
    # Level 0: input compensations are identically zero, so one TwoSum suffices.
    half = n // 2
    s, c = two_sum(arr[..., : 2 * half : 2], arr[..., 1 : 2 * half : 2], xp=xp)
    if n % 2 == 1:
        tail = arr[..., -1:]
        s = xp.concatenate((s, tail), axis=-1)
        c = xp.concatenate((c, xp.zeros_like(tail)), axis=-1)
    while s.shape[-1] > 1:
        w = s.shape[-1]
        half = w // 2
        sn, cn = pair_add(
            (s[..., : 2 * half : 2], c[..., : 2 * half : 2]),
            (s[..., 1 : 2 * half : 2], c[..., 1 : 2 * half : 2]),
            xp=xp,
        )
        if w % 2 == 1:
            sn = xp.concatenate((sn, s[..., -1:]), axis=-1)
            cn = xp.concatenate((cn, c[..., -1:]), axis=-1)
        s, c = sn, cn
    return s[..., 0], c[..., 0]


def compensated_axis_sum(values, *, axis=1, xp):
    """Compensated fixed-tree sum over one entity axis (collapsed to binary64)."""
    s, c = compensated_axis_pair(values, axis=axis, xp=xp)
    return s + c


def compensated_total_pair(arrays, *, xp):
    """Chained compensated (s, c) sum over axis=1 across a sequence of [S, N_k] arrays."""
    pair = None
    for arr in arrays:
        term = compensated_axis_pair(arr, axis=1, xp=xp)
        pair = term if pair is None else pair_add(pair, term, xp=xp)
    if pair is None:
        raise ValueError("compensated_total_pair requires at least one array")
    return pair


def add_total_term(result, values, *, xp, sign=1):
    """Fold a [S, N] entity array along axis=1 into result['total'] with compensation.

    Chains into result['_total_pair'] when tracked by an enclosing ledger builder, and
    otherwise falls back to pair_add against result['total'] so standalone callers work
    without extra keys.
    """
    arr = -values if sign < 0 else values
    term = compensated_axis_pair(arr, axis=1, xp=xp)
    if TOTAL_PAIR_KEY in result:
        pair = pair_add(result[TOTAL_PAIR_KEY], term, xp=xp)
        result[TOTAL_PAIR_KEY] = pair
    else:
        base = xp.asarray(result["total"], dtype=xp.float64)
        pair = pair_add((base, xp.zeros_like(base)), term, xp=xp)
    result["total"] = pair[0] + pair[1]
    return result["total"]


def add_total_vector(result, vec, *, xp, sign=1):
    """Fold a per-species [S] vector into result['total'] with compensation."""
    v = xp.asarray(-vec if sign < 0 else vec, dtype=xp.float64)
    term = (v, xp.zeros_like(v))
    if TOTAL_PAIR_KEY in result:
        pair = pair_add(result[TOTAL_PAIR_KEY], term, xp=xp)
        result[TOTAL_PAIR_KEY] = pair
    else:
        base = xp.asarray(result["total"], dtype=xp.float64)
        pair = pair_add((base, xp.zeros_like(base)), term, xp=xp)
    result["total"] = pair[0] + pair[1]
    return result["total"]


def finalize_total(result):
    """Drop internal compensation pair before returning a public ledger dictionary."""
    result.pop(TOTAL_PAIR_KEY, None)
    return result
