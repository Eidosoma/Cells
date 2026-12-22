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
- chaining (s, c) across cancelling arrays (such as cell increments, local
  reaction terms, and finite-fuel transporter production) preserves double-double
  precision until final collapse.

All helpers in this module sum strictly over entity axes (never the species axis).
"""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

TOTAL_PAIR_KEY = "_total_pair"
OUTSIDE_PAIR_KEY = "_outside_pair"

# Pure-host flag set while an enclosing host check loop already holds np.errstate(all="ignore").
# Never read on traced JAX paths (xp is not np).
_HOST_ERRSTATE_IGNORED: ContextVar[bool] = ContextVar(
    "_cells_compensated_sum_host_errstate_ignored", default=False
)


@contextmanager
def host_errstate_ignored():
    """Run host compensated reductions under a single outer ``np.errstate(all='ignore')``."""
    if _HOST_ERRSTATE_IGNORED.get():
        yield
        return
    with np.errstate(all="ignore"):
        token = _HOST_ERRSTATE_IGNORED.set(True)
        try:
            yield
        finally:
            _HOST_ERRSTATE_IGNORED.reset(token)


def _two_sum_np(a, b):
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _pair_add_np(a, b):
    sa, ca = a
    sb, cb = b
    s, e = _two_sum_np(sa, sb)
    c = (ca + cb) + e
    return _two_sum_np(s, c)


def _compensated_axis_pair_np(arr):
    n = arr.shape[-1]
    if n == 0:
        z = np.zeros(arr.shape[:-1], dtype=arr.dtype)
        return z, z
    if n == 1:
        s0 = arr[..., 0]
        return s0, np.zeros_like(s0)
    half = n // 2
    s, c = _two_sum_np(arr[..., : 2 * half : 2], arr[..., 1 : 2 * half : 2])
    if n % 2 == 1:
        tail = arr[..., -1:]
        s = np.concatenate((s, tail), axis=-1)
        c = np.concatenate((c, np.zeros_like(tail)), axis=-1)
    while s.shape[-1] > 1:
        w = s.shape[-1]
        half = w // 2
        sn, cn = _pair_add_np(
            (s[..., : 2 * half : 2], c[..., : 2 * half : 2]),
            (s[..., 1 : 2 * half : 2], c[..., 1 : 2 * half : 2]),
        )
        if w % 2 == 1:
            sn = np.concatenate((sn, s[..., -1:]), axis=-1)
            cn = np.concatenate((cn, c[..., -1:]), axis=-1)
        s, c = sn, cn
    return s[..., 0], c[..., 0]


def _barrier(value, xp):
    """jax.lax.optimization_barrier on the device; the identity on the host."""
    if xp is np:
        return value
    import jax

    return jax.lax.optimization_barrier(value)


def _check_sign(sign):
    if sign not in (1, -1):
        raise ValueError(f"sign must be 1 or -1, got {sign}")


def two_sum(a, b, *, xp):
    """Knuth's error-free transformation (s, e) with s + e == a + b for finite binary64."""
    if xp is np:
        if _HOST_ERRSTATE_IGNORED.get():
            return _two_sum_np(a, b)
        with np.errstate(invalid="ignore", over="ignore"):
            return _two_sum_np(a, b)
    s = _barrier(a + b, xp)
    v = _barrier(s - a, xp)
    e = _barrier(_barrier(a - _barrier(s - v, xp), xp) + _barrier(b - v, xp), xp)
    return s, e


def pair_add(a, b, *, xp):
    """Add two compensated (s, c) pairs into a renormalized compensated (s, c) pair."""
    if xp is np:
        if _HOST_ERRSTATE_IGNORED.get():
            return _pair_add_np(a, b)
        with np.errstate(invalid="ignore", over="ignore"):
            return _pair_add_np(a, b)
    sa, ca = a
    sb, cb = b
    s, e = two_sum(sa, sb, xp=xp)
    c = _barrier(_barrier(ca + cb, xp) + e, xp)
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
    if xp is np:
        if _HOST_ERRSTATE_IGNORED.get():
            return _compensated_axis_pair_np(arr)
        with np.errstate(invalid="ignore", over="ignore"):
            return _compensated_axis_pair_np(arr)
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
    arr = xp.asarray(values, dtype=xp.float64)
    norm_axis = axis + arr.ndim if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= arr.ndim:
        raise ValueError(f"axis {axis} out of range for array with {arr.ndim} dimensions")
    if arr.shape[norm_axis] == 1:
        return xp.squeeze(arr, axis=norm_axis)
    s, c = compensated_axis_pair(arr, axis=norm_axis, xp=xp)
    return s + c


def compensated_total_pair(arrays, *, xp):
    """Chained compensated (s, c) sum over axis=1 across a sequence of [S, N_k] arrays."""
    if xp is np:
        pair = None
        if _HOST_ERRSTATE_IGNORED.get():
            for arr in arrays:
                a = np.asarray(arr, dtype=np.float64)
                if a.ndim < 2:
                    raise ValueError(f"axis 1 out of range for array with {a.ndim} dimensions")
                if a.ndim != 2:
                    a = np.moveaxis(a, 1, -1)
                term = _compensated_axis_pair_np(a)
                pair = term if pair is None else _pair_add_np(pair, term)
        else:
            with np.errstate(invalid="ignore", over="ignore"):
                for arr in arrays:
                    a = np.asarray(arr, dtype=np.float64)
                    if a.ndim < 2:
                        raise ValueError(f"axis 1 out of range for array with {a.ndim} dimensions")
                    if a.ndim != 2:
                        a = np.moveaxis(a, 1, -1)
                    term = _compensated_axis_pair_np(a)
                    pair = term if pair is None else _pair_add_np(pair, term)
        if pair is None:
            raise ValueError("compensated_total_pair requires at least one array")
        return pair
    pair = None
    for arr in arrays:
        term = compensated_axis_pair(arr, axis=1, xp=xp)
        pair = term if pair is None else pair_add(pair, term, xp=xp)
    if pair is None:
        raise ValueError("compensated_total_pair requires at least one array")
    return pair


def add_total_pair(result, pair, *, xp, sign=1):
    """Fold a compensated (s, c) [S] pair into result['total'] with full pair chaining."""
    _check_sign(sign)
    if xp is np:
        s = np.asarray(pair[0], dtype=np.float64)
        c = np.asarray(pair[1], dtype=np.float64)
        term = (-s, -c) if sign < 0 else (s, c)
        if TOTAL_PAIR_KEY in result:
            acc = (
                _pair_add_np(result[TOTAL_PAIR_KEY], term)
                if _HOST_ERRSTATE_IGNORED.get()
                else pair_add(result[TOTAL_PAIR_KEY], term, xp=np)
            )
            result[TOTAL_PAIR_KEY] = acc
        else:
            base = np.asarray(result["total"], dtype=np.float64)
            acc = (
                _pair_add_np((base, np.zeros_like(base)), term)
                if _HOST_ERRSTATE_IGNORED.get()
                else pair_add((base, np.zeros_like(base)), term, xp=np)
            )
        result["total"] = acc[0] + acc[1]
        return result["total"]
    s = xp.asarray(pair[0], dtype=xp.float64)
    c = xp.asarray(pair[1], dtype=xp.float64)
    term = (-s, -c) if sign < 0 else (s, c)
    if TOTAL_PAIR_KEY in result:
        acc = pair_add(result[TOTAL_PAIR_KEY], term, xp=xp)
        result[TOTAL_PAIR_KEY] = acc
    else:
        base = xp.asarray(result["total"], dtype=xp.float64)
        acc = pair_add((base, xp.zeros_like(base)), term, xp=xp)
    result["total"] = acc[0] + acc[1]
    return result["total"]


def add_total_term(result, values, *, xp, sign=1):
    """Fold a [S, N] entity array along axis=1 into result['total'] with compensation.

    Chains into result['_total_pair'] when tracked by an enclosing ledger builder, and
    otherwise falls back to pair_add against result['total'] so standalone callers work
    without extra keys.
    """
    _check_sign(sign)
    arr = xp.asarray(values, dtype=xp.float64)
    term = compensated_axis_pair(-arr if sign < 0 else arr, axis=1, xp=xp)
    return add_total_pair(result, term, xp=xp, sign=1)


def add_total_vector(result, vec, *, xp, sign=1):
    """Fold a per-species [S] vector into result['total'] with compensation."""
    _check_sign(sign)
    v = xp.asarray(vec, dtype=xp.float64)
    return add_total_pair(result, (v, xp.zeros_like(v)), xp=xp, sign=sign)


def finalize_total(result):
    """Drop internal compensation pair before returning a public ledger dictionary."""
    result.pop(TOTAL_PAIR_KEY, None)
    return result


def add_outside_pair(result, pair, *, xp, sign=1):
    """Fold a compensated (s, c) [S, O] pair into result['outside'] with full pair chaining."""
    _check_sign(sign)
    if xp is np:
        s = np.asarray(pair[0], dtype=np.float64)
        c = np.asarray(pair[1], dtype=np.float64)
        term = (-s, -c) if sign < 0 else (s, c)
        if OUTSIDE_PAIR_KEY in result:
            acc = (
                _pair_add_np(result[OUTSIDE_PAIR_KEY], term)
                if _HOST_ERRSTATE_IGNORED.get()
                else pair_add(result[OUTSIDE_PAIR_KEY], term, xp=np)
            )
            result[OUTSIDE_PAIR_KEY] = acc
        else:
            base = np.asarray(result["outside"], dtype=np.float64)
            acc = (
                _pair_add_np((base, np.zeros_like(base)), term)
                if _HOST_ERRSTATE_IGNORED.get()
                else pair_add((base, np.zeros_like(base)), term, xp=np)
            )
        result["outside"] = acc[0] + acc[1]
        return result["outside"]
    s = xp.asarray(pair[0], dtype=xp.float64)
    c = xp.asarray(pair[1], dtype=xp.float64)
    term = (-s, -c) if sign < 0 else (s, c)
    if OUTSIDE_PAIR_KEY in result:
        acc = pair_add(result[OUTSIDE_PAIR_KEY], term, xp=xp)
        result[OUTSIDE_PAIR_KEY] = acc
    else:
        base = xp.asarray(result["outside"], dtype=xp.float64)
        acc = pair_add((base, xp.zeros_like(base)), term, xp=xp)
    result["outside"] = acc[0] + acc[1]
    return result["outside"]


def add_outside_term(result, values, *, xp, sign=1):
    """Fold a [S, O] outside-node array into result['outside'] with compensation."""
    _check_sign(sign)
    arr = xp.asarray(values, dtype=xp.float64)
    return add_outside_pair(result, (arr, xp.zeros_like(arr)), xp=xp, sign=sign)


def finalize_outside(result):
    """Drop internal outside compensation pair before returning a public ledger dictionary."""
    result.pop(OUTSIDE_PAIR_KEY, None)
    return result
