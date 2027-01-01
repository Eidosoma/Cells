"""cells.binding.rapid_binding@1: the rapid-equilibrium binding closure for several ligands on multi-form binders
(seam C; docs/CORE_SEAMS_DESIGN.md §5 and §19 as amended on 18 November 2026).

The generalisation of cells.kind.rapid_proton_buffer@1 (B4, laws/reactions/rapid_proton_buffer.py): at a node,
ligand rows L (H, Mg, Ca, ...) and binder rows B whose forms the species registry declares
(registry/species_registry.py, ``forms``). Each binder row holds its total T_B; each ligand row holds
its total equivalents T_L, the free ligand plus every bound one counted from each binder's base form
(negative counts allowed: a form below its base). Charge depends on the totals only, so the field
solve is exact as it stands. Every species here is a free ligand or a binder's form.

The equilibrium, from the one authority. With u_L = ln x_L (free ligand, mM) and each form's
stability in the mM frame, ln beta'_f = ln beta_f - (sum_L n_L,f) ln c0 (species_registry
.form_log_constants), a binder's forms are c_f = T_B p_f, p_f = exp(a_f - ln P_B), with
a_f = ln beta'_f + sum_L n_L,f u_L and P_B = sum_f e^(a_f) (the binding polynomial, taken by
log-sum-exp). The conservation residual is g_L = x_L + sum_B T_B <n_L>_B - T_L.

The solve (free_ligands), at every stage, with no loop count that depends on data:
- one ligand on binders of one one-step form each (B4's case): B4's free_proton, with each
  binder's K from species_registry.one_step_dissociation_constant_mM, bit for bit with B4;
- otherwise: Newton on the strictly convex dual Phi(u) = sum_L (e^u_L - T_L u_L) + sum_B T_B ln P_B.
  Its gradient is g, and its Hessian H = diag(x) + sum_B T_B Cov_B(n) is positive definite. A fixed
  number of iterations each take the step d = -H^-1 g (an unrolled Cholesky solve of the static
  L x L system), capped at STEP_CAP in ln units. Armijo backtracking on each connected ligand set's
  own Phi runs over a fixed ladder of halvings, and the full step is taken once max |d| <= FULL_STEP.
  A ligand the node's binders do not bind is not held there and is left at ln T_L.
- converged: |g_L| <= RESIDUAL_RTOL A_L at every held ligand, with A_L = x_L + sum_B T_B
  <|n_L|>_B the residual's own scale (CORE_SEAMS §19 as amended: identical to RESIDUAL_RTOL T_L
  wherever every count is >= 0); every input finite and every binder total nonnegative. Otherwise
  the read is invalid and the step is refused, as B4's is.
- jointly valid (amendment C4, the core-seams references; given the network's margin vertices):
  t* > 0 at every node that holds a ligand. t* is the largest amount every free ligand can keep,
  t* = min over the ligand simplex of lambda.T - sum_B T_B min_f lambda.n_f. The per-ligand
  floors are its values at the simplex's corners, necessary but not sufficient once counts have
  both signs. The function is linear on each cell of an arrangement set by the counts alone (the
  hyperplanes lambda.(n_f - n_g) = 0 of each binder's forms, and the simplex's facets), so its
  minimum lies at a vertex of that arrangement: margin_vertices enumerates them exactly on the
  host, in rationals, and joint_margin takes the minimum over them at run time. A vertex that
  weighs a ligand the node does not hold is left out.

The free energy (CORE_SEAMS §19 as amended, the booked term). In pJ, with n = c V (fmol):
E_c = RT sum_s n_s (ln c_s - 1 - ln beta'_s) over the free ligands (beta' = 1) and every form, which
is G* - sum_r T_r mu°'_r with the stored rows' standard parts in @3's 1 mM frame. Its derivatives are
RT ln of each row's free form, free ligand or free base, in mM. G* = E_c + sum_r T_r mu°'_r.
S_c = E_c - sum_r ideal_r, where ideal_r = RT T_r (ln(T_r/V) - 1) is @3's per-row term; it is
undefined where a total is <= 0, and phase 1 books it.

Its change from increments (booked_change_pJ; the @3 owner's finding under X2, CORE_SEAMS_STEP0
§9.4). At the dual's optimum, S_c = -RT [sum_L (V x_L - N_L u_L) + sum_B N_B ln P_B(u) +
sum_L N_L (ln(N_L/V) - 1)], N the rows' amounts: the binders' ideal terms cancel. Its change since
the start, every term at the change's own scale (dN the stored increments, du = u - u_s):
  - the dual's move at the new totals: sum_L (V x_L,s expm1(du_L) - N_L du_L) +
    sum_B N_B log1p(sum_f p_f,s expm1(n_f.du));
  - the totals' move at the start's optimum: -sum_L dN_L u_L,s + sum_B dN_B ln P_B,s;
  - the ligands' ideal terms in @3's stable form: dN (ln(N_s/V) - 1) + N log1p(dN/N_s).
The dual is stationary at its optimum, so the solves' errors at either end, and the solve's own
rounding of its totals, enter only at second order. The difference of two bulk values would
carry their rounding instead (2 to 3 units in the last place of S_c, about 1e-12 pJ at 3,583 pJ),
far above the change X2 counts. The volume is the node's declared one, held constant.

The envelope (lag_first_order): the closure's first-order lag behind the kinetic binding network,
per ligand. The unit steps f + L <=> g (g = f + e_L, through declared forms) carry k_on per binding
and the one-way fluxes F = k_on x_L c_f at the speciation. The linearised network is
Lap = S diag(F) S^T over the species. Under a drive d (a ligand row's moves enter its free ligand,
a binder row's its base form), the lag y = delta ln c solves Lap y = d - dc*/dt with
M diag(c) y = 0, where M is the conservation matrix. It reduces to B4's estimate for one two-form
buffer.

Pure functions in the xp style of laws/: no state, no layout objects beyond arrays, no clipping.
Arrays put the ligand, binder or form axes first and the node axes last.
"""

import functools
import math

import numpy as np

from cells.laws.electrochemistry import R
from cells.laws.reactions import rapid_proton_buffer as b4
from cells.modules import BindingLaw, Citation

READ_ID = "cells.binding.rapid_binding@1"
RESIDUAL_RTOL = 1e-13  # |g_L| / A_L at the returned root; above it the read fails.
NEWTON_STEPS = 48  # Fixed: 2.5 x the worst first convergence (19) over 2471 swept states.
LINE_STEPS = 10  # Armijo halvings evaluated at every iteration.
STEP_CAP = 4.0  # The largest change of any ln x_L in one iteration.
FULL_STEP = 0.25  # max |d| (ln units) at or below which the full Newton step is taken.
FULL_STEP_FORM_SPAN = 1.0  # Max across-form log-weight shift span allowing the full-step shortcut.
ARMIJO = 1e-4
TINY_mM = 1e-300  # The start's floor for a free ligand, mM.
SMALL_FORM_TAIL = 1e-8  # Below this, log1p and shifted Cov avoid 1 + s cancellation.
RAY_CANCEL_RATIO = 0.05  # Below this M/G on a multi-ligand ray, adapt Newton to the ray.
_EPS64 = float(np.finfo(np.float64).eps)
_NORM_DRIFT_TOL = 8.0 * _EPS64  # Past this |sum(p) - 1| drift, switch to w/z and PSD Cov.
_SCORE_COMP_SCALE = 64.0  # Above this max form-score magnitude, ULP >= 2^-45: compensate scores.
_CHOL_ILL_COND = 1e-8  # Below this Schur pivot / |H_ii|, switch sensitivity/lag to congruence.
_SOLVE_ILL_COND = 1e-2  # Below this Schur pivot / max(|H_ii|, scale), refine in congruence frame.
CONGRUENT_STEPS = 16  # Fixed cancellation-free congruent Newton steps per macro-pass.
_VELTKAMP_SPLIT = float((1 << 27) + 1)
_CF_STEPS = 34  # Guarantees all continued-fraction convergents with q <= 2^20 (F_31 > 2^20).
_CF_MAX_Q = float(1 << 20)
_EXACT_INT_CAP = float(1 << 44)  # Keeps cleared_v * counts exact in IEEE-754 float64.
LAG_BUDGET_PX = b4.LAG_BUDGET_PH  # 1e-3 in log10 units of every free ligand, B4's budget.
LN10 = math.log(10.0)


def _jax_loop(xp):
    if xp is np:
        return None
    import jax

    return jax.lax.fori_loop


def _barrier(value, xp):
    """jax.lax.optimization_barrier on the device; the identity on the host."""
    if xp is np:
        return value
    import jax

    return jax.lax.optimization_barrier(value)


def _stop_grad(value, xp):
    """Stop AD through pure floating-point rounding-error terms (primal no-op, zero barriers)."""
    if xp is np:
        return value
    import jax

    return jax.lax.stop_gradient(value)


def _two_sum_fast(a, b, *, xp):
    """Barrier-free Knuth TwoSum (s, e) with s + e == a + b; safe inside JAX fori_loop and AD."""
    if xp is np:
        with np.errstate(invalid="ignore", over="ignore"):
            s = a + b
            v = s - a
            e = (a - (s - v)) + (b - v)
            ok = np.isfinite(s) & np.isfinite(e)
            return s, np.where(ok, e, 0.0)
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    ok = xp.isfinite(s) & xp.isfinite(e)
    return s, _stop_grad(xp.where(ok, e, 0.0), xp)


def _two_prod_fast(a, b, *, xp):
    """Barrier-free Dekker TwoProd (p, e) with p + e == a * b; safe inside JAX fori_loop and AD."""
    if xp is np:
        with np.errstate(invalid="ignore", over="ignore"):
            p = a * b
            ca = _VELTKAMP_SPLIT * a
            ah = ca - (ca - a)
            al = a - ah
            cb = _VELTKAMP_SPLIT * b
            bh = cb - (cb - b)
            bl = b - bh
            e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
            ok = np.isfinite(p) & np.isfinite(e)
            return p, np.where(ok, e, 0.0)
    p = a * b
    ca = _VELTKAMP_SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _VELTKAMP_SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    ok = xp.isfinite(p) & xp.isfinite(e)
    return p, _stop_grad(xp.where(ok, e, 0.0), xp)


def _two_sum(a, b, *, xp):
    """Knuth's error-free transformation: (s, e) with s + e == a + b exactly in R."""
    if xp is np:
        with np.errstate(invalid="ignore", over="ignore"):
            s = a + b
            v = s - a
            e = (a - (s - v)) + (b - v)
            return s, e
    s = _barrier(a + b, xp)
    v = _barrier(s - a, xp)
    e = _barrier(_barrier(a - _barrier(s - v, xp), xp) + _barrier(b - v, xp), xp)
    return s, e


def _two_prod(a, b, *, xp):
    """Dekker's error-free product: (p, e) with p + e == a * b exactly in R."""
    if xp is np:
        with np.errstate(invalid="ignore", over="ignore"):
            p = a * b
            ca = _VELTKAMP_SPLIT * a
            ah = ca - (ca - a)
            al = a - ah
            cb = _VELTKAMP_SPLIT * b
            bh = cb - (cb - b)
            bl = b - bh
            e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
            ok = np.isfinite(p) & np.isfinite(e)
            return p, np.where(ok, e, 0.0)
    p = _barrier(a * b, xp)
    ca = _barrier(_VELTKAMP_SPLIT * a, xp)
    ah = _barrier(ca - _barrier(ca - a, xp), xp)
    al = _barrier(a - ah, xp)
    cb = _barrier(_VELTKAMP_SPLIT * b, xp)
    bh = _barrier(cb - _barrier(cb - b, xp), xp)
    bl = _barrier(b - bh, xp)
    t1 = _barrier(_barrier(ah * bh, xp) - p, xp)
    t2 = _barrier(t1 + _barrier(ah * bl, xp), xp)
    t3 = _barrier(t2 + _barrier(al * bh, xp), xp)
    e = _barrier(t3 + _barrier(al * bl, xp), xp)
    ok = xp.isfinite(p) & xp.isfinite(e)
    return p, xp.where(ok, e, 0.0)


def _exact_sum_axis0(terms, *, xp):
    """Order-independent exact-sign, faithfully rounded sum of `terms [M, ...]` along axis 0.

    Shewchuk's Grow-Expansion (Theorem 12) followed by branchless Compress (Theorem 23), built from
    Knuth's TwoSum with JAX optimization barriers so host NumPy and compiled JAX execute identical
    IEEE-754 operations. Non-finite inputs fall back to xp.sum.
    """
    m = terms.shape[0]
    if m == 0:
        return xp.zeros(terms.shape[1:], dtype=terms.dtype)
    if m == 1:
        return terms[0]
    if m == 2:
        return terms[0] + terms[1]
    all_finite = xp.all(xp.isfinite(terms), axis=0)
    safe = xp.where(all_finite[None], terms, 0.0)
    exp = [safe[0]]
    for k in range(1, m):
        q = safe[k]
        for i in range(k):
            q, h = _two_sum(q, exp[i], xp=xp)
            exp[i] = h
        exp.append(q)
    q = exp[m - 1]
    top = [None] * m
    for i in range(m - 2, -1, -1):
        s, r = _two_sum(q, exp[i], xp=xp)
        nz = r != 0.0
        top[i + 1] = xp.where(nz, s, 0.0)
        q = xp.where(nz, r, s)
    top[0] = q
    q = top[0]
    for i in range(1, m):
        q = _barrier(q + top[i], xp)
    if xp is np:
        with np.errstate(invalid="ignore", over="ignore"):
            fallback = xp.sum(terms, axis=0)
    else:
        fallback = xp.sum(terms, axis=0)
    return xp.where(all_finite & xp.isfinite(q), q, fallback)


def _lowest_counts(counts, present, *, xp):
    """min_f n_L,f [B, L] over present forms (<= 0; the base form is always present with 0)."""
    return xp.min(xp.where(present[:, :, None], counts, 0.0), axis=1)


def _ligand_room(total_ligand, total_binder, lowest, *, xp):
    """T_L - sum_B T_B min_f n_L,f [L, ...] (mM), with T_L inside the exact sum so signed totals
    near the floor never cancel catastrophically or depend on binder order."""
    shape = (1,) * (total_ligand.ndim - 1)
    low_b = lowest.reshape(lowest.shape + shape)  # [B, L, 1, ...]
    nonzero = low_b != 0.0
    bind_vals = xp.where(nonzero, total_binder[:, None], 0.0)
    bind_hi, bind_lo = _two_prod(xp.where(nonzero, -low_b, 0.0), bind_vals, xp=xp)
    terms = xp.concatenate((total_ligand[None], bind_hi, bind_lo), axis=0)  # [1 + 2*B, L, ...]
    return _exact_sum_axis0(terms, xp=xp)


def _vec_gcd(a, b, *, xp):
    """Vectorized Euclidean GCD on exact nonnegative float64 integers (min(a, b) <= 2^20)."""

    def body(_, state):
        x, y = state
        nz = y > 0.0
        sy = xp.where(nz, y, 1.0)
        rem = xp.where(nz, x - sy * xp.floor(x / sy), 0.0)
        return xp.where(nz, y, x), rem

    loop = _jax_loop(xp)
    if loop is None:
        state = (a, b)
        for i in range(_CF_STEPS):
            state = body(i, state)
            if bool(np.all(state[1] == 0.0)):
                break
        return state[0]
    return loop(0, _CF_STEPS, body, (a, b))[0]


def _clear_vertex_denominators(vertices, *, xp):
    """(cleared [V, L], scale [V]): reconstruct exact primitive integer rays on rational vertex
    rows via fixed-step continued fractions (q <= 2^20) and row-wise integer LCM, so exact-sum
    margins never pick up binary64 rounding from normalized simplex weights like 1/3 or 117/271."""
    finite = xp.isfinite(vertices) & (vertices >= 0.0)
    safe_v = xp.where(finite, vertices, 0.0)
    shape = safe_v.shape
    dtype = vertices.dtype

    # Exact integer entries (e.g. unnormalized rays) bypass the denominator search cleanly.
    r0 = xp.rint(safe_v)
    is_int = finite & (r0 <= _EXACT_INT_CAP) & (safe_v == r0)

    p0 = xp.zeros(shape, dtype=dtype)
    p1 = xp.ones(shape, dtype=dtype)
    q0 = xp.ones(shape, dtype=dtype)
    q1 = xp.zeros(shape, dtype=dtype)
    rem = xp.where(is_int, 0.0, safe_v)
    best_p = xp.where(is_int, r0, 0.0)
    best_q = xp.ones(shape, dtype=dtype)
    found = is_int
    dead = is_int | ~finite

    def cf_step(_, state):
        p0, p1, q0, q1, rem, best_p, best_q, found, dead = state
        active = ~found & ~dead
        a = xp.where(active, xp.floor(xp.minimum(rem, _CF_MAX_Q + 1.0)), 0.0)
        p2 = a * p1 + p0
        q2 = a * q1 + q0
        within = active & (q2 >= 1.0) & (q2 <= _CF_MAX_Q) & (p2 <= _EXACT_INT_CAP)
        tol = 4.0 * _EPS64 * xp.maximum(1.0, p2)
        same_zero = (p2 == 0.0) == (safe_v == 0.0)
        hit = within & same_zero & (xp.abs(safe_v * q2 - p2) <= tol)
        best_p = xp.where(hit, p2, best_p)
        best_q = xp.where(hit, q2, best_q)
        found = found | hit
        frac = xp.where(within & ~hit, rem - a, 0.0)
        keep = within & ~hit & (frac > 0.0)
        safe_frac = xp.where(keep, frac, 1.0)
        rem_next = xp.where(keep, 1.0 / safe_frac, 0.0)
        dead = dead | (active & ~hit & ~keep)
        p0 = xp.where(keep, p1, p0)
        p1 = xp.where(keep, p2, p1)
        q0 = xp.where(keep, q1, q0)
        q1 = xp.where(keep, q2, q1)
        return p0, p1, q0, q1, rem_next, best_p, best_q, found, dead

    init = (p0, p1, q0, q1, rem, best_p, best_q, found, dead)
    loop = _jax_loop(xp)
    if loop is None:
        st = init
        for i in range(_CF_STEPS):
            st = cf_step(i, st)
            if bool(np.all(st[7] | st[8])):
                break
    else:
        st = loop(0, _CF_STEPS, cf_step, init)
    _, _, _, _, _, p, q, ok_entry, _ = st

    row_ok = xp.all(ok_entry, axis=1)
    nl = vertices.shape[1]
    denom = xp.where(row_ok, q[:, 0], 1.0)
    ok_lcm = row_ok
    for j in range(1, nl):
        qj = xp.where(ok_lcm, q[:, j], 1.0)
        g = _vec_gcd(denom, qj, xp=xp)
        d_next = (denom / xp.maximum(g, 1.0)) * qj
        ok_lcm = ok_lcm & (d_next <= _EXACT_INT_CAP)
        denom = xp.where(ok_lcm, d_next, 1.0)
    mult = xp.where(ok_lcm[:, None], xp.rint(denom[:, None] / xp.maximum(q, 1.0)), 1.0)
    cleared_cand = p * mult
    use = ok_lcm & (denom >= 1.0) & xp.all(cleared_cand <= _EXACT_INT_CAP, axis=1)
    scale = xp.where(use, denom, 1.0)
    cleared = xp.where(use[:, None], cleared_cand, vertices)
    return cleared, scale


def _vertex_margins(total_ligand, total_binder, counts, present, vertices, held, *, xp):
    """Per-vertex cleared-ray margin data, computed once per solve and shared across joint_margin,
    ray-adapted Newton precomputation and the projected shared-balance check."""
    shape = (1,) * (total_ligand.ndim - 1)
    cleared, scale = _clear_vertex_denominators(vertices, xp=xp)
    v_shape = cleared.shape + shape
    support = (vertices > 0.0).reshape(v_shape)  # [V, L, 1, ...]
    allowed = xp.all(~support | held[None], axis=1)  # [V, ...]
    w = cleared.reshape(v_shape)
    lig_vals = xp.where(support, total_ligand[None], 0.0)
    lig_hi, lig_lo = _two_prod(xp.where(support, w, 0.0), lig_vals, xp=xp)
    projected = xp.einsum("vl,bfl->vbf", cleared, counts)
    lowest_v = xp.min(xp.where(present[None], projected, xp.inf), axis=2)  # [V, B]
    low_b = lowest_v.reshape(lowest_v.shape + shape)
    nonzero = low_b != 0.0
    bind_vals = xp.where(nonzero, total_binder[None], 0.0)
    bind_hi, bind_lo = _two_prod(xp.where(nonzero, -low_b, 0.0), bind_vals, xp=xp)
    terms = xp.concatenate((lig_hi, bind_hi, lig_lo, bind_lo), axis=1)  # [V, 2*(L + B), ...]
    ray_margins = _exact_sum_axis0(xp.moveaxis(terms, 1, 0), xp=xp)  # [V, ...]
    norm_margins = ray_margins / scale.reshape((scale.shape[0],) + shape)
    ray_gross = xp.sum(xp.abs(lig_hi), axis=1) + xp.sum(xp.abs(bind_hi), axis=1)
    return dict(
        cleared=cleared,
        scale=scale,
        support=support,
        allowed=allowed,
        projected=projected,
        lowest_v=lowest_v,
        ray_margins=ray_margins,
        norm_margins=norm_margins,
        ray_gross=ray_gross,
    )


def _log_partition(a, mask, *, xp):
    """(ln P [B, ...], p [B, F, ...]) from masked form log weights a [B, F, ...].

    Uses log1p on the non-anchor forms whenever their sum is below SMALL_FORM_TAIL so tiny
    secondary forms (down to 1e-300) are never swallowed by + 1.0, while keeping ordinary states
    bitwise identical to log(sum(exp(a - top))).
    """
    a = xp.where(mask, a, -xp.inf)
    top = xp.max(a, axis=1)  # The base is always present, so finite.
    idx = xp.argmax(a, axis=1)
    shape = (1,) * (a.ndim - 2)
    anchor = xp.arange(a.shape[1]).reshape((1, a.shape[1]) + shape) == idx[:, None]
    other = mask & ~anchor
    shifted = xp.where(other, a - top[:, None], -xp.inf)
    rest = xp.sum(xp.where(other, xp.exp(shifted), 0.0), axis=1)
    small = rest < SMALL_FORM_TAIL
    log_offset = xp.log1p(xp.where(small, rest, 0.0))
    shifted_all = a - top[:, None]
    w = xp.exp(shifted_all)
    z = xp.sum(w, axis=1)
    log_p_std = top + xp.log(z)
    log_p = xp.where(small, top + log_offset, log_p_std)
    p_exp = xp.where(mask, xp.exp(a - log_p[:, None]), 0.0)
    drift = xp.abs(xp.sum(p_exp, axis=1) - 1.0)
    renorm = ~xp.isfinite(log_p) | (drift > _NORM_DRIFT_TOL)
    p_std = xp.where(renorm[:, None], w / z[:, None], p_exp)
    p = xp.where(
        mask,
        xp.where(
            small[:, None],
            xp.exp(shifted_all - log_offset[:, None]),
            p_std,
        ),
        0.0,
    )
    return log_p, p


def _forms_dd_log(u, lb, counts, mask, *, xp):
    """Compensated (a_hi [B, F, ...], ln P [B, ...], p [B, F, ...], ln p [B, F, ...]) preserving
    product and sum rounding errors through anchor subtraction (Lean BindingContrast). ln p stays
    finite for present forms even when exp(ln p) underflows to 0."""
    nb, nf, nl = counts.shape
    tail = u.shape[1:]
    shape = (1,) * len(tail)
    a_hi = xp.broadcast_to(lb, (nb, nf) + tail)
    a_lo = xp.zeros((nb, nf) + tail, dtype=u.dtype)
    for lig in range(nl):
        c_l = counts[:, :, lig].reshape((nb, nf) + shape)
        u_eff = xp.where(c_l != 0.0, u[lig][None, None], 0.0)
        p_l, e_l = _two_prod_fast(c_l, u_eff, xp=xp)
        a_hi, s_err = _two_sum_fast(a_hi, p_l, xp=xp)
        a_lo = a_lo + (s_err + e_l)
    a_hi_m = xp.where(mask, a_hi, -xp.inf)
    keep = mask & ~xp.isneginf(a_hi)
    a_lo_m = xp.where(mask & xp.isfinite(a_hi), a_lo, 0.0)
    idx = xp.argmax(a_hi_m, axis=1)
    anchor = xp.arange(nf).reshape((1, nf) + shape) == idx[:, None]
    anc_f = anchor.astype(u.dtype)
    safe_hi = xp.where(keep, a_hi, 0.0)
    top_hi = xp.einsum("bf...,bf...->b...", anc_f, safe_hi)
    top_lo = xp.einsum("bf...,bf...->b...", anc_f, a_lo_m)
    d_hi, d_err = _two_sum_fast(safe_hi, -top_hi[:, None], xp=xp)
    delta = xp.where(keep, d_hi + (d_err + (a_lo_m - top_lo[:, None])), -xp.inf)
    top2 = _stop_grad(xp.maximum(xp.max(delta, axis=1), 0.0), xp)
    other_keep = keep & ~anchor
    rest = xp.sum(
        xp.where(
            other_keep,
            xp.exp(xp.where(other_keep, xp.where(keep, delta, 0.0) - top2[:, None], 0.0)),
            0.0,
        ),
        axis=1,
    )
    small = (top2 == 0.0) & (rest < SMALL_FORM_TAIL)
    log_offset = xp.log1p(xp.where(small, rest, 0.0))
    shifted_all = xp.where(keep, xp.where(keep, delta, 0.0) - top2[:, None], -xp.inf)
    w = xp.where(keep, xp.exp(xp.where(keep, shifted_all, 0.0)), 0.0)
    z = xp.sum(w, axis=1)
    pos_z = ~small & (z > 0.0)
    log_z = xp.log(xp.where(pos_z, z, 1.0))
    log_p_std = top_hi + (top_lo + top2 + log_z)
    log_p = xp.where(small, top_hi + (top_lo + log_offset), log_p_std)
    delta_off = xp.where(keep, delta, 0.0) - log_offset[:, None]
    d_log = xp.where(
        keep,
        xp.where(
            small[:, None],
            delta_off,
            xp.where(keep, shifted_all, 0.0) - log_z[:, None],
        ),
        -xp.inf,
    )
    p = xp.where(
        keep,
        xp.where(
            small[:, None],
            xp.exp(xp.where(keep & small[:, None], delta_off, 0.0)),
            w / xp.where(pos_z, z, 1.0)[:, None],
        ),
        0.0,
    )
    return a_hi_m, log_p, p, d_log


def _forms_dd(u, lb, counts, mask, *, xp):
    """Compensated (a_hi [B, F, ...], ln P [B, ...], p [B, F, ...]) preserving product and sum
    rounding errors through anchor subtraction (Lean BindingContrast)."""
    a_hi_m, log_p, p, _ = _forms_dd_log(u, lb, counts, mask, xp=xp)
    return a_hi_m, log_p, p


def _log_probs_basic(a, mask, *, xp):
    """Branchless (ln p [B, F, ...], p [B, F, ...]) from masked form log weights a [B, F, ...].
    Zero lax.cond, zero barriers and zero Veltkamp splits (compile-lean inside fori_loop)."""
    a_m = xp.where(mask, a, -xp.inf)
    top = xp.max(a_m, axis=1)
    top_fin = xp.isfinite(top)
    safe_top = xp.where(top_fin, top, 0.0)
    idx = xp.argmax(a_m, axis=1)
    shape = (1,) * (a.ndim - 2)
    anchor = xp.arange(a.shape[1]).reshape((1, a.shape[1]) + shape) == idx[:, None]
    keep = mask & top_fin[:, None] & ~xp.isneginf(a_m)
    shifted = xp.where(keep, xp.where(keep, a_m, 0.0) - safe_top[:, None], -xp.inf)
    other = keep & ~anchor
    rest = xp.sum(xp.where(other, xp.exp(xp.where(other, shifted, 0.0)), 0.0), axis=1)
    small = rest < SMALL_FORM_TAIL
    log_offset = xp.log1p(xp.where(small, rest, 0.0))
    w = xp.where(keep, xp.exp(xp.where(keep, shifted, 0.0)), 0.0)
    z = xp.sum(w, axis=1)
    pos_z = ~small & (z > 0.0)
    log_z = xp.log(xp.where(pos_z, z, 1.0))
    shift_off = xp.where(keep, shifted, 0.0) - log_offset[:, None]
    d_log = xp.where(
        keep,
        xp.where(
            small[:, None],
            shift_off,
            xp.where(keep, shifted, 0.0) - log_z[:, None],
        ),
        -xp.inf,
    )
    p = xp.where(
        keep,
        xp.where(
            small[:, None],
            xp.exp(xp.where(keep & small[:, None], shift_off, 0.0)),
            w / xp.where(pos_z, z, 1.0)[:, None],
        ),
        0.0,
    )
    return d_log, p


def _forms(u, log_beta, counts, present, *, compensated=False, xp):
    """(a [B, F, ...], ln P [B, ...], p [B, F, ...]): each form's log weight, the binding
    polynomial and the form fractions at u [L, ...].

    When compensated=True and a binder's max form-score magnitude exceeds _SCORE_COMP_SCALE,
    preserves product/sum rounding errors through anchor subtraction (Lean BindingContrast).
    Defaults to False so the fixed-step Newton fori_loop stays compile-lean."""
    shape = (1,) * (u.ndim - 1)
    lb = log_beta.reshape(log_beta.shape + shape)
    mask = present.reshape(present.shape + shape)
    a_s = xp.where(mask, lb + xp.einsum("bfl,l...->bf...", counts, u), -xp.inf)
    lp_s, p_s = _log_partition(a_s, mask, xp=xp)
    if not compensated:
        return a_s, lp_s, p_s
    u_fin = xp.where(xp.isfinite(u), xp.abs(u), 0.0)
    score_scale = xp.max(
        xp.where(mask, xp.abs(lb) + xp.einsum("bfl,l...->bf...", xp.abs(counts), u_fin), 0.0),
        axis=1,
    )
    need_comp = score_scale > _SCORE_COMP_SCALE
    if xp is np:
        if not bool(np.any(need_comp)):
            return a_s, lp_s, p_s
        a_c, lp_c, p_c = _forms_dd(u, lb, counts, mask, xp=np)
        return (
            np.where(need_comp[:, None], a_c, a_s),
            np.where(need_comp, lp_c, lp_s),
            np.where(need_comp[:, None], p_c, p_s),
        )
    import jax

    def refine(args):
        u_in, lb_in, a0, lp0, p0 = args
        a_c, lp_c, p_c = _forms_dd(u_in, lb_in, counts, mask, xp=xp)
        return (
            xp.where(need_comp[:, None], a_c, a0),
            xp.where(need_comp, lp_c, lp0),
            xp.where(need_comp[:, None], p_c, p0),
        )

    return jax.lax.cond(
        xp.any(need_comp),
        refine,
        lambda args: (args[2], args[3], args[4]),
        (u, lb, a_s, lp_s, p_s),
    )


def _cov_ldl_unsafe(cov, *, xp):
    """[B, ...]: True where symmetric raw covariance [B, L, L, ...] fails Sylvester's LDL^T PSD
    criterion (negative/non-finite pivot or nonzero off-diagonal on a zero pivot)."""
    nl = cov.shape[1]
    bad = xp.zeros(cov.shape[0:1] + cov.shape[3:], dtype=bool)
    diag = []
    low = [[None] * nl for _ in range(nl)]
    for i in range(nl):
        for j in range(i):
            s = cov[:, i, j]
            for k in range(j):
                s = s - low[i][k] * low[j][k] * diag[k]
            zero_d = diag[j] <= 0.0
            bad = bad | (zero_d & (s != 0.0))
            low[i][j] = xp.where(zero_d, 0.0, s / xp.where(zero_d, 1.0, diag[j]))
        s = cov[:, i, i]
        for k in range(i):
            s = s - low[i][k] * low[i][k] * diag[k]
        bad = bad | ~xp.isfinite(s) | (s < 0.0)
        diag.append(xp.where(s > 0.0, s, 0.0))
    return bad


def _moments(p, counts, *, xp):
    """(<n> [B, L, ...], <|n|> [B, L, ...], Cov [B, L, L, ...]) of each binder's form fractions.

    Preserves the raw second-moment covariance on well-conditioned ordinary states (0-ULP D148
    parity) and switches to anchor-centered PSD sum-of-squares form whenever a form dominates
    (rest_p < SMALL_FORM_TAIL), sum(p) drifts past _NORM_DRIFT_TOL, or raw Cov fails LDL^T PSD.
    """
    mean = xp.einsum("bf...,bfl->bl...", p, counts)
    absolute = xp.einsum("bf...,bfl->bl...", p, xp.abs(counts))
    second = xp.einsum("bf...,bfl,bfm->blm...", p, counts, counts)
    cov_raw = second - mean[:, :, None] * mean[:, None, :]
    shape = (1,) * (p.ndim - 2)
    idx = xp.argmax(p, axis=1)
    anchor = xp.arange(p.shape[1]).reshape((1, p.shape[1]) + shape) == idx[:, None]
    rest_p = xp.sum(xp.where(~anchor, p, 0.0), axis=1)
    extreme = rest_p < SMALL_FORM_TAIL
    drift_bad = xp.abs(xp.sum(p, axis=1) - 1.0) > _NORM_DRIFT_TOL
    use_psd = extreme | drift_bad | _cov_ldl_unsafe(cov_raw, xp=xp)

    def make_psd(p_in):
        center = xp.einsum("bf...,bfl->bl...", anchor.astype(p_in.dtype), counts)
        dc = counts.reshape(counts.shape + shape) - center[:, None]
        dmean = xp.einsum("bf...,bfl...->bl...", p_in, dc)
        diff = dc - dmean[:, None]
        return xp.einsum("bf...,bfl...,bfm...->blm...", p_in, diff, diff)

    if xp is np:
        cov = (
            np.where(use_psd[:, None, None], make_psd(p), cov_raw)
            if bool(np.any(use_psd))
            else cov_raw
        )
    else:
        import jax

        cov = jax.lax.cond(
            xp.any(use_psd),
            lambda args: xp.where(use_psd[:, None, None], make_psd(args[0]), args[1]),
            lambda args: args[1],
            (p, cov_raw),
        )
    return mean, absolute, cov


def _moments_general(p, n_tilde, *, xp):
    """(<n_tilde> [B, L, ...], Cov [B, L, L, ...], anchor [B, F, ...]) for node-dependent
    transformed counts n_tilde [B, F, L, ...], with anchor-centered PSD Cov."""
    mean = xp.einsum("bf...,bfl...->bl...", p, n_tilde)
    shape = (1,) * (p.ndim - 2)
    idx = xp.argmax(p, axis=1)
    anchor = xp.arange(p.shape[1]).reshape((1, p.shape[1]) + shape) == idx[:, None]
    center = xp.einsum("bf...,bfl...->bl...", anchor.astype(p.dtype), n_tilde)
    dc = n_tilde - center[:, None]
    dmean = xp.einsum("bf...,bfl...->bl...", p, dc)
    diff = dc - dmean[:, None]
    cov = xp.einsum("bf...,bfl...,bfm...->blm...", p, diff, diff)
    return mean, cov, anchor


def _floor_precomp(total_ligand, total_binder, log_beta, counts, present, held, *, xp):
    """Loop-invariant per-ligand floor and shifted-dual arrays, hoisted out of fori_loop."""
    shape = (1,) * (total_ligand.ndim - 1)
    mask = present.reshape(present.shape + shape)
    lowest = _lowest_counts(counts, present, xp=xp)
    room = _ligand_room(total_ligand, total_binder, lowest, xp=xp)
    use_floor = held & (total_ligand < 0.0) & (room < -total_ligand)
    res_shifted = xp.where(present[:, :, None], counts - lowest[:, None, :], 0.0)
    eff_low = xp.where(use_floor[None], lowest.reshape(lowest.shape + shape), 0.0)
    phi_shifted = xp.where(
        mask[:, :, None],
        counts.reshape(counts.shape + shape) - eff_low[:, None],
        0.0,
    )
    at_floor = mask & xp.all(phi_shifted == 0.0, axis=2)
    has_floor = xp.any(at_floor, axis=1)
    lb = log_beta.reshape(log_beta.shape + shape)
    floor_beta = xp.where(has_floor, xp.max(xp.where(at_floor, lb, -xp.inf), axis=1), 0.0)
    phi_lb = lb - floor_beta[:, None]
    phi_eff_t = xp.where(use_floor, room, total_ligand)
    return dict(
        mask=mask,
        lowest=lowest,
        room=room,
        use_floor=use_floor,
        res_shifted=res_shifted,
        phi_shifted=phi_shifted,
        phi_lb=phi_lb,
        phi_eff_t=phi_eff_t,
    )


def _residual_from_state(x, p, total_ligand, total_binder, counts, held, floor_pre, *, xp):
    """(g [L, ...], A [L, ...]) from already evaluated (x, p) and hoisted floor_pre."""
    mean = xp.einsum("bf...,bfl->bl...", p, counts)
    absolute = xp.einsum("bf...,bfl->bl...", p, xp.abs(counts))
    bound = xp.einsum("b...,bl...->l...", total_binder, mean)
    g_std = x + bound - total_ligand
    shifted_mean = xp.einsum("bf...,bfl->bl...", p, floor_pre["res_shifted"])
    shifted_bound = xp.einsum("b...,bl...->l...", total_binder, shifted_mean)
    g_floor = x + shifted_bound - floor_pre["room"]
    g = xp.where(floor_pre["use_floor"], g_floor, g_std)
    scale = x + xp.einsum("b...,bl...->l...", total_binder, absolute)
    return xp.where(held, g, 0.0), xp.where(held, scale, 0.0)


def residual(u, total_ligand, total_binder, log_beta, counts, present, held, *, xp):
    """(g [L, ...], A [L, ...]): the conservation residual and its scale at u, in mM, held
    ligands only (0 elsewhere). total_binder [B, ...] is 0 where a binder is not held."""
    x = xp.exp(u)
    _, _, p = _forms(u, log_beta, counts, present, compensated=True, xp=xp)
    floor_pre = _floor_precomp(total_ligand, total_binder, log_beta, counts, present, held, xp=xp)
    return _residual_from_state(x, p, total_ligand, total_binder, counts, held, floor_pre, xp=xp)


def _hessian(u, total_binder, log_beta, counts, present, held, *, compensated=True, xp):
    x = xp.exp(u)
    _, _, p = _forms(u, log_beta, counts, present, compensated=compensated, xp=xp)
    _, _, cov = _moments(p, counts, xp=xp)
    hess = xp.einsum("b...,blm...->lm...", total_binder, cov)
    n = u.shape[0]
    eye = xp.eye(n).reshape((n, n) + (1,) * (u.ndim - 1))
    both = held[:, None] & held[None, :]
    # Unheld ligands take the identity: their step is zero.
    return xp.where(both, hess + eye * x[:, None], eye)


def _spd_solve_checked(hess, rhs, *, xp):
    """(hess^-1 rhs, ill [...]): Cholesky solve identical to _spd_solve, also flagging nodes
    where any Schur pivot dropped to or below _CHOL_ILL_COND * |hess[i, i]| (or non-finite)."""
    n = rhs.shape[0]
    low = [[None] * n for _ in range(n)]
    ill = xp.zeros(hess.shape[2:], dtype=bool)
    for i in range(n):
        for j in range(i + 1):
            s = hess[i, j]
            for k in range(j):
                s = s - low[i][k] * low[j][k]
            if i == j:
                diag_abs = xp.abs(hess[i, i])
                ill = ill | ~xp.isfinite(s) | (s <= _CHOL_ILL_COND * diag_abs)
                floor = _EPS64 * diag_abs
                s = xp.where(xp.isfinite(s) & (floor > 0.0) & (s <= floor), floor, s)
                pos_s = s > 0.0
                low[i][j] = xp.where(pos_s, xp.sqrt(xp.where(pos_s, s, 1.0)), 0.0)
            else:
                pos_j = low[j][j] > 0.0
                low[i][j] = xp.where(pos_j, s / xp.where(pos_j, low[j][j], 1.0), 0.0)
    y = []
    for i in range(n):
        s = rhs[i]
        for k in range(i):
            s = s - low[i][k] * y[k]
        pos_i = low[i][i] > 0.0
        y.append(xp.where(pos_i, s / xp.where(pos_i, low[i][i], 1.0), 0.0))
    out = [None] * n
    for i in reversed(range(n)):
        s = y[i]
        for k in range(i + 1, n):
            s = s - low[k][i] * out[k]
        pos_i = low[i][i] > 0.0
        out[i] = xp.where(pos_i, s / xp.where(pos_i, low[i][i], 1.0), 0.0)
    return xp.stack(out), ill


def _spd_ill(mat, *, xp):
    """[...] boolean marking nodes where symmetric matrix mat [n, n, ...] fails Cholesky
    conditioning (non-finite or Schur pivot <= _CHOL_ILL_COND * |mat[i, i]|)."""
    n = mat.shape[0]
    low = [[None] * n for _ in range(n)]
    ill = xp.zeros(mat.shape[2:], dtype=bool)
    for i in range(n):
        for j in range(i + 1):
            s = mat[i, j]
            for k in range(j):
                s = s - low[i][k] * low[j][k]
            if i == j:
                diag_abs = xp.abs(mat[i, i])
                ill = ill | ~xp.isfinite(s) | (s <= _CHOL_ILL_COND * diag_abs)
                floor = _EPS64 * diag_abs
                s = xp.where(xp.isfinite(s) & (floor > 0.0) & (s <= floor), floor, s)
                pos_s = s > 0.0
                low[i][j] = xp.where(pos_s, xp.sqrt(xp.where(pos_s, s, 1.0)), 0.0)
            else:
                pos_j = low[j][j] > 0.0
                low[i][j] = xp.where(pos_j, s / xp.where(pos_j, low[j][j], 1.0), 0.0)
    return ill


def _spd_ill_scale(hess, eff_scale, held, *, threshold=_SOLVE_ILL_COND, xp):
    """[...] boolean flagging nodes where any held ligand's Cholesky Schur pivot drops to or below
    threshold * max(|hess[i, i]|, eff_scale[i]) or is non-finite."""
    n = hess.shape[0]
    low = [[None] * n for _ in range(n)]
    ill = xp.zeros(hess.shape[2:], dtype=bool)
    for i in range(n):
        for j in range(i + 1):
            s = hess[i, j]
            for k in range(j):
                s = s - low[i][k] * low[j][k]
            if i == j:
                diag_abs = xp.abs(hess[i, i])
                denom = xp.maximum(diag_abs, eff_scale[i])
                ill = ill | (held[i] & (~xp.isfinite(s) | (s <= threshold * denom)))
                floor = _EPS64 * diag_abs
                s = xp.where(xp.isfinite(s) & (floor > 0.0) & (s <= floor), floor, s)
                pos_s = s > 0.0
                low[i][j] = xp.where(pos_s, xp.sqrt(xp.where(pos_s, s, 1.0)), 0.0)
            else:
                pos_j = low[j][j] > 0.0
                low[i][j] = xp.where(pos_j, s / xp.where(pos_j, low[j][j], 1.0), 0.0)
    return ill


def _reduce_conservation(conservation, conc, *, xp):
    """Concentration-ordered exact row reduction of conservation M [R, S] -> M_tilde [R, S, ...],
    applied before multiplying by conc so dominant species cancel out of later rows of the
    conservation Gram matrix M_tilde diag(c) M_tilde^T (Lean BindingInverse)."""
    rows, n_s = conservation.shape
    tail = conc.shape[1:]
    shape = (1,) * len(tail)
    c_raw = _stop_grad(conc, xp)
    c_val = xp.where(xp.isfinite(c_raw) & (c_raw > 0.0), c_raw, 0.0)
    m_rows = [
        xp.broadcast_to(conservation[r].reshape((n_s,) + shape), (n_s,) + tail) for r in range(rows)
    ]
    for step in range(rows - 1):
        rem = rows - step
        sq_sum = sum(m_rows[step + off] * m_rows[step + off] for off in range(rem))
        col_energy = c_val * sq_sum
        best_s = xp.argmax(col_energy, axis=0)
        pick_s = (xp.arange(n_s).reshape((n_s,) + shape) == best_s[None]).astype(c_val.dtype)
        best_e = xp.einsum("s...,s...->...", pick_s, col_energy)
        vals = [xp.einsum("s...,s...->...", pick_s, m_rows[step + off]) for off in range(rem)]
        scores = xp.stack(
            [xp.where(xp.abs(v) > 0.0, xp.abs(v), xp.inf) for v in vals], axis=0
        )
        piv_off = xp.argmin(scores, axis=0)
        piv_row = sum(
            xp.where((piv_off == off)[None], m_rows[step + off], 0.0) for off in range(rem)
        )
        piv_val = sum(xp.where(piv_off == off, vals[off], 0.0) for off in range(rem))
        active = (best_e > 0.0) & (xp.abs(piv_val) > 0.0)
        new_rows = list(m_rows)
        new_rows[step] = xp.where(active[None], piv_row, m_rows[step])
        for off in range(1, rem):
            row_o = xp.where((piv_off == off)[None], m_rows[step], m_rows[step + off])
            val_o = xp.where(piv_off == off, vals[0], vals[off])
            cand = piv_val[None] * row_o - val_o[None] * piv_row
            rmax = xp.max(xp.abs(cand), axis=0)
            need_s = (rmax > 0.0) & xp.isfinite(rmax)
            pow2 = xp.exp2(-xp.floor(xp.log2(xp.where(need_s, rmax, 1.0))))
            cand = xp.where(need_s[None], cand * pow2[None], cand)
            do_el = active & (val_o != 0.0) & (rmax > 0.0) & xp.all(xp.isfinite(cand), axis=0)
            new_rows[step + off] = xp.where(
                active[None], xp.where(do_el[None], cand, row_o), m_rows[step + off]
            )
        m_rows = new_rows
    return xp.stack(m_rows, axis=0)


def _safe_total_b(base_free, log_p, member, *, xp):
    """Reconstruct T_B = base_free * exp(log_p) without 0 * inf = NaN or XLA subnormal flush."""
    if xp is np:
        pos = member & np.isfinite(base_free) & (base_free > 0.0)
        direct = pos & (np.abs(log_p) <= 600.0)
        safe_lp = np.where(direct, log_p, 0.0)
        safe_bf = np.where(pos, base_free, 1.0)
        with np.errstate(over="ignore", under="ignore"):
            log_tb = np.where(pos & ~direct, np.log(safe_bf) + log_p, 0.0)
            return np.where(
                direct, safe_bf * np.exp(safe_lp), np.where(pos, np.exp(log_tb), 0.0)
            )
    import jax

    bits = jax.lax.bitcast_convert_type(_stop_grad(base_free, xp), xp.uint64)
    exp_bits = (bits >> xp.uint64(52)) & xp.uint64(0x7FF)
    mant = bits & xp.uint64((1 << 52) - 1)
    is_pos_fin = (bits > xp.uint64(0)) & (bits < xp.uint64(0x7FF0000000000000))
    pos = member & is_pos_fin
    is_sub = pos & (exp_bits == xp.uint64(0))
    direct = pos & ~is_sub & (xp.abs(log_p) <= 600.0)
    safe_lp = xp.where(direct, log_p, 0.0)
    safe_norm = xp.where(pos & ~is_sub, base_free, 1.0)
    safe_mant = xp.where(is_sub, mant.astype(base_free.dtype), 1.0)
    log_bf = xp.where(is_sub, xp.log(safe_mant) - 1074.0 * math.log(2.0), xp.log(safe_norm))
    log_tb = xp.where(pos & ~direct, log_bf + log_p, 0.0)
    return xp.where(direct, safe_norm * xp.exp(safe_lp), xp.where(pos, xp.exp(log_tb), 0.0))


def _congruence_basis(x_held, total_b, p, counts, present, held, *, xp):
    """Exact rank-revealing congruence basis A [L, L, ...] (L >= 2) aligning later columns with
    the exact integer nullspace of the dominant stiff binder transitions and free ligands."""
    nb, nf, nl = counts.shape
    tail = x_held.shape[1:]
    shape = (1,) * len(tail)
    idx = xp.argmax(p, axis=1)
    anchor = xp.arange(nf).reshape((1, nf) + shape) == idx[:, None]
    center = xp.einsum("bf...,bfl->bl...", anchor.astype(p.dtype), counts)
    dc = counts.reshape((nb, nf, nl) + shape) - center[:, None]
    mask = present.reshape((nb, nf) + shape) & ~anchor
    dc = xp.where(mask[:, :, None] & held[None, None, :], dc, 0.0)
    w_b = xp.where(mask, total_b[:, None] * p, 0.0).reshape((nb * nf,) + tail)
    v_b = xp.moveaxis(dc.reshape((nb * nf, nl) + tail), 1, 0)  # [L, B*F, ...]
    eye = xp.eye(nl, dtype=p.dtype).reshape((nl, nl) + shape)
    v_f = xp.broadcast_to(eye, (nl, nl) + tail)
    vecs = xp.concatenate((v_f, v_b), axis=1)  # [L, L + B*F, ...]
    weights = xp.concatenate((x_held, w_b), axis=0)
    nm = nl + nb * nf

    cols = [xp.broadcast_to(eye[:, j], (nl,) + tail) for j in range(nl)]
    for step in range(nl - 1):
        rem = nl - step
        r_list = [xp.einsum("lm...,l...->m...", vecs, cols[step + off]) for off in range(rem)]
        rem_sq = sum(r * r for r in r_list)
        energy = weights * rem_sq
        best = xp.argmax(energy, axis=0)
        pick = (xp.arange(nm).reshape((nm,) + shape) == best[None]).astype(p.dtype)
        best_e = xp.einsum("m...,m...->...", pick, energy)
        row = [xp.einsum("m...,m...->...", pick, r) for r in r_list]
        piv_off = xp.argmax(xp.stack([xp.abs(v) for v in row], axis=0), axis=0)
        piv_col = sum(xp.where((piv_off == off)[None], cols[step + off], 0.0) for off in range(rem))
        piv_val = sum(xp.where(piv_off == off, row[off], 0.0) for off in range(rem))
        active = (best_e > 0.0) & (xp.abs(piv_val) > 0.0)
        new_cols = list(cols)
        new_cols[step] = xp.where(active[None], piv_col, cols[step])
        for off in range(1, rem):
            col_o = xp.where((piv_off == off)[None], cols[step], cols[step + off])
            val_o = xp.where(piv_off == off, row[0], row[off])
            cand = piv_val[None] * col_o - val_o[None] * piv_col
            cmax = xp.max(xp.abs(cand), axis=0)
            need_s = (cmax > 1.0) & xp.isfinite(cmax)
            exp_s = -xp.floor(xp.log2(xp.where(need_s, cmax, 1.0))).astype(xp.int32)
            pow2 = xp.ldexp(xp.ones_like(cmax), exp_s)
            cand = xp.where(need_s[None], cand * pow2[None], cand)
            do_el = active & (val_o != 0.0) & (cmax > 0.0) & xp.all(xp.isfinite(cand), axis=0)
            new_cols[step + off] = xp.where(
                active[None], xp.where(do_el[None], cand, col_o), cols[step + off]
            )
        cols = new_cols
    return xp.stack(cols, axis=1)  # [L, L, ...]


def _spd_solve(hess, rhs, *, xp):
    """hess^-1 rhs for a static n x n symmetric positive definite hess [n, n, ...], unrolled
    (Cholesky, no pivoting: a block-diagonal system solves blockwise, exactly as its blocks).
    Applies a tiny Gill-Murray diagonal floor only when rounding in a near-singular Schur
    complement drives a finite pivot below eps * |hess[i, i]|."""
    n = rhs.shape[0]
    low = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = hess[i, j]
            for k in range(j):
                s = s - low[i][k] * low[j][k]
            if i == j:
                floor = _EPS64 * xp.abs(hess[i, i])
                s = xp.where(xp.isfinite(s) & (floor > 0.0) & (s <= floor), floor, s)
                low[i][j] = xp.sqrt(s)
            else:
                low[i][j] = s / low[j][j]
    y = []
    for i in range(n):
        s = rhs[i]
        for k in range(i):
            s = s - low[i][k] * y[k]
        y.append(s / low[i][i])
    out = [None] * n
    for i in reversed(range(n)):
        s = y[i]
        for k in range(i + 1, n):
            s = s - low[k][i] * out[k]
        out[i] = s / low[i][i]
    return xp.stack(out)


def _phi_from_precomp(u, total_binder, held, comp_l, comp_b, floor_pre, *, xp):
    """Phi per connected ligand set [C, ...] using hoisted floor-shift precomputations."""
    a = floor_pre["phi_lb"] + xp.einsum("bfl...,l...->bf...", floor_pre["phi_shifted"], u)
    log_p, _ = _log_partition(a, floor_pre["mask"], xp=xp)
    ligand = xp.where(held, xp.exp(u) - floor_pre["phi_eff_t"] * u, 0.0)
    binder = total_binder * log_p
    return xp.einsum("cl...,l...->c...", comp_l, ligand) + xp.einsum(
        "cb...,b...->c...", comp_b, binder
    )


def _phi(u, total_ligand, total_binder, log_beta, counts, present, held, comp_l, comp_b, *, xp):
    """Phi per connected ligand set [C, ...]: sum over its held ligands of e^u - T u, plus
    sum over its binders of T_B ln P_B. Where a held ligand sits closer to its negative floor
    than to zero (T_L < 0 and room < -T_L), shifts that ligand's counts to the floor so
    cancellation between -T_L u and sum_B T_B ln P_B never swamps Armijo backtracking."""
    floor_pre = _floor_precomp(total_ligand, total_binder, log_beta, counts, present, held, xp=xp)
    return _phi_from_precomp(u, total_binder, held, comp_l, comp_b, floor_pre, xp=xp)


def admissible_floor(total_binder, counts, present, *, xp):
    """sum_B T_B min_f n_L,f [L, ...] (mM): a ligand total at or below it has no speciation (for
    one ligand exactly; with several ligands and mixed-sign counts only necessarily, CORE_SEAMS §19
    as amended: the joint condition is the solve's own validity)."""
    lowest = _lowest_counts(counts, present, xp=xp)
    return xp.einsum("b...,bl->l...", total_binder, lowest)


def _ray_precomp(total_ligand, total_binder, counts, present, held, comp_l, floor_pre, vm, *, xp):
    """Hoisted ray-adapted Newton basis A (u = A z) for components near a multi-ligand feasibility
    facet (0 < M_v < RAY_CANCEL_RATIO * G_v). Aligning one coordinate axis with the tightest ray
    eliminates O(1) cancellation in the gradient, Hessian Cholesky factor and Armijo energy step."""
    nl = total_ligand.shape[0]
    nb = total_binder.shape[0]
    tail = total_ligand.shape[1:]
    shape = (1,) * len(tail)
    cleared = vm["cleared"]
    nv = cleared.shape[0]
    allowed = vm["allowed"]
    lowest_v = vm["lowest_v"]
    ray_margins = vm["ray_margins"]
    ray_gross = vm["ray_gross"]

    multi = (xp.sum(cleared > 0.0, axis=1) >= 2).reshape((nv,) + shape)
    cl_bool = comp_l > 0.0
    supp_v = (cleared > 0.0).reshape((1, nv, nl) + shape)
    in_comp = xp.all(~supp_v | cl_bool[:, None], axis=2) & xp.any(supp_v & cl_bool[:, None], axis=2)
    tight = allowed & multi & (ray_margins > 0.0) & (ray_margins < RAY_CANCEL_RATIO * ray_gross)
    cand = in_comp & tight[None]
    comp_use_ray = xp.any(cand, axis=1)  # [C, ...]

    safe_gross = xp.maximum(ray_gross, TINY_mM)
    ratio = xp.where(tight, ray_margins / safe_gross, xp.inf)
    score = xp.where(cand, ratio[None], xp.inf)
    best_v = xp.argmin(score, axis=1)  # [C, ...]
    pick = (xp.arange(nv).reshape((1, nv) + shape) == best_v[:, None]).astype(total_ligand.dtype)
    safe_rm = xp.where(xp.isfinite(ray_margins), ray_margins, 0.0)
    w_c = xp.einsum("cv...,vl->cl...", pick, cleared)  # [C, L, ...]
    m_c = xp.einsum("cv...,v...->c...", pick, safe_rm)  # [C, ...]
    low_c = xp.einsum("cv...,vb->cb...", pick, lowest_v)  # [C, B, ...]

    k_c = xp.argmax(xp.where(cl_bool, w_c, -1.0), axis=1)  # [C, ...]
    is_pivot_c = comp_use_ray[:, None] & (xp.arange(nl).reshape((1, nl) + shape) == k_c[:, None])
    is_pivot = xp.any(is_pivot_c, axis=0)  # [L, ...]
    piv_f = is_pivot_c.astype(total_ligand.dtype)

    eye = xp.eye(nl, dtype=total_ligand.dtype).reshape((nl, nl) + shape)
    ray_col = xp.einsum("cj...,cl...->lj...", piv_f, w_c)
    basis = xp.where(is_pivot[None, :], ray_col, eye)  # [L, L, ...]
    piv_m = xp.einsum("cj...,c...->j...", piv_f, m_c)
    piv_low = xp.einsum("cj...,cb...->bj...", piv_f, low_c)
    base_low = xp.where(
        floor_pre["use_floor"][None], floor_pre["lowest"].reshape((nb, nl) + shape), 0.0
    )
    eff_t = xp.where(is_pivot, piv_m, floor_pre["phi_eff_t"])
    eff_low = xp.where(is_pivot[None], piv_low, base_low)
    a_counts = xp.einsum("bfl,lj...->bfj...", counts, basis)
    raw_tilde = a_counts - eff_low[:, None]
    shifted = xp.where(is_pivot[None, None], xp.maximum(raw_tilde, 0.0), raw_tilde)
    n_tilde = xp.where(floor_pre["mask"][:, :, None], shifted, 0.0)

    # Projected balance implies w_c[l] x_l <= m_c for every ligand weighed by the active ray.
    use_f = comp_use_ray.astype(total_ligand.dtype)
    ray_w = xp.einsum("c...,cl...->l...", use_f, w_c)
    ray_m = xp.einsum("c...,cl...,c...->l...", use_f, cl_bool.astype(total_ligand.dtype), m_c)
    has_cap = held & (ray_w > 0.0) & (ray_m > 0.0)
    u_cap = xp.where(has_cap, ray_m / xp.where(has_cap, ray_w, 1.0), xp.inf)
    room_held = xp.where(held, floor_pre["room"], total_ligand)
    start = xp.where(has_cap, xp.minimum(room_held, u_cap), room_held)
    u0 = xp.log(xp.maximum(start, TINY_mM))
    return dict(comp_use_ray=comp_use_ray, basis=basis, eff_t=eff_t, n_tilde=n_tilde, u0=u0)


def _delta_phi_ray(x, p, anchor, mask, n_tilde, eff_t, total_binder, held, comp_l, comp_b,
                   dz_t, du_t, *, xp):
    """Cancellation-free Phi(u + du_t) - Phi(u) per connected set [C, ...] in z-coordinates."""
    lig = xp.where(held, x * xp.expm1(du_t) - eff_t * dz_t, 0.0)
    s = xp.where(mask, xp.einsum("bfl...,l...->bf...", n_tilde, dz_t), 0.0)
    s_anchor = xp.einsum("bf...,bf...->b...", anchor.astype(p.dtype), s)
    other = mask & ~anchor
    r = xp.where(other, s - s_anchor[:, None], 0.0)
    r_max = xp.max(xp.where(mask, r, -xp.inf), axis=1)
    use_log1p = r_max <= 50.0
    safe_r = xp.where(other & use_log1p[:, None], r, 0.0)
    delta_small = s_anchor + xp.log1p(xp.sum(xp.where(other, p * xp.expm1(safe_r), 0.0), axis=1))
    s_max = xp.max(xp.where(mask, s, -xp.inf), axis=1)
    safe_s = xp.where(mask & ~use_log1p[:, None], s - s_max[:, None], -xp.inf)
    sum_big = xp.sum(xp.where(mask, p * xp.exp(safe_s), 0.0), axis=1)
    delta_big = s_max + xp.log(xp.where(use_log1p, 1.0, sum_big))
    delta_log_p = xp.where(use_log1p, delta_small, delta_big)
    binder = xp.where(total_binder > 0.0, total_binder * delta_log_p, 0.0)
    return xp.einsum("cl...,l...->c...", comp_l, lig) + xp.einsum(
        "cb...,b...->c...", comp_b, binder
    )


def _form_span(shift_bf, mask, comp_b, total_binder, *, xp):
    """[C, ...]: largest across-present-form log-weight shift span among each component's
    active binders (Lean BindingGuard.spread / BindingArmijo)."""
    hi = xp.max(xp.where(mask, shift_bf, -xp.inf), axis=1)
    lo = xp.min(xp.where(mask, shift_bf, xp.inf), axis=1)
    span = hi - lo
    active = (comp_b > 0.0) & (total_binder[None] > 0.0)
    return xp.max(xp.where(active, span[None], 0.0), axis=1)


def _newton_solve(total_ligand, total_binder, log_beta, counts, present, held, comp_l, comp_b,
                  *, floor_pre, vm, steps, xp):
    """Fixed-iteration dual Newton with hoisted floor/ray precomputations (0 exact sums in loop)."""
    nl = total_ligand.shape[0]
    shape = (1,) * (total_ligand.ndim - 1)
    eye = xp.eye(nl, dtype=total_ligand.dtype).reshape((nl, nl) + shape)
    both = held[:, None] & held[None, :]
    ladder = [0.5**k for k in range(LINE_STEPS)]
    loop = _jax_loop(xp)
    room_held = xp.where(held, floor_pre["room"], total_ligand)
    u0_std = xp.log(xp.maximum(room_held, TINY_mM))

    def step_std(_, u):
        x = xp.exp(u)
        _, _, p = _forms(u, log_beta, counts, present, xp=xp)
        mean, _, cov = _moments(p, counts, xp=xp)
        bound = xp.einsum("b...,bl...->l...", total_binder, mean)
        g_std = x + bound - total_ligand
        shifted_mean = xp.einsum("bf...,bfl->bl...", p, floor_pre["res_shifted"])
        shifted_bound = xp.einsum("b...,bl...->l...", total_binder, shifted_mean)
        g_floor = x + shifted_bound - floor_pre["room"]
        g = xp.where(held, xp.where(floor_pre["use_floor"], g_floor, g_std), 0.0)
        hess = xp.where(both, xp.einsum("b...,blm...->lm...", total_binder, cov) + eye * x[:, None],
                        eye)
        d = -_spd_solve(hess, g, xp=xp)
        size = xp.einsum("cl...,l...->cl...", comp_l, xp.abs(d)).max(axis=1)  # [C, ...]
        cap = STEP_CAP / xp.maximum(size, STEP_CAP)
        phi0 = _phi_from_precomp(u, total_binder, held, comp_l, comp_b, floor_pre, xp=xp)
        slope = xp.einsum("cl...,l...->c...", comp_l, g * d)
        chosen = xp.zeros_like(cap)
        found = xp.zeros(cap.shape, dtype=bool)
        for t in ladder:
            trial = cap * t
            u_t = u + xp.einsum("cl...,c...->l...", comp_l, trial) * d
            phi = _phi_from_precomp(u_t, total_binder, held, comp_l, comp_b, floor_pre, xp=xp)
            ok = (phi <= phi0 + ARMIJO * trial * slope) & ~found
            chosen = xp.where(ok, trial, chosen)
            found = found | ok
        span = _form_span(
            xp.einsum("bfl,l...->bf...", counts, d), floor_pre["mask"], comp_b, total_binder, xp=xp
        )
        chosen = xp.where((size <= FULL_STEP) & (span <= FULL_STEP_FORM_SPAN), 1.0, chosen)
        return u + xp.einsum("cl...,c...->l...", comp_l, chosen) * d

    def run_std(u_init):
        if loop is None:
            u = u_init
            for i in range(steps):
                u = step_std(i, u)
            return u
        return loop(0, steps, step_std, u_init)

    if vm is None or nl < 2:
        return run_std(u0_std)

    ray_pre = _ray_precomp(
        total_ligand, total_binder, counts, present, held, comp_l, floor_pre, vm, xp=xp
    )
    if xp is np and not bool(np.any(ray_pre["comp_use_ray"])):
        return run_std(u0_std)

    basis = ray_pre["basis"]
    eff_t = ray_pre["eff_t"]
    n_tilde = ray_pre["n_tilde"]
    mask = floor_pre["mask"]

    def step_ray(_, u):
        x = xp.exp(u)
        x_held = xp.where(held, x, 0.0)
        _, _, p = _forms(u, log_beta, counts, present, xp=xp)
        mean_z, cov_z, anchor = _moments_general(p, n_tilde, xp=xp)
        ax = xp.einsum("lj...,l...->j...", basis, x_held)
        bound_z = xp.einsum("b...,bl...->l...", total_binder, mean_z)
        g_z = xp.where(held, ax + bound_z - eff_t, 0.0)
        x_hess = xp.einsum("li...,l...,lj...->ij...", basis, x_held, basis)
        b_hess = xp.einsum("b...,blm...->lm...", total_binder, cov_z)
        hess_z = xp.where(both, x_hess + b_hess, eye)
        dz = -_spd_solve(hess_z, g_z, xp=xp)
        du = xp.einsum("lj...,j...->l...", basis, dz)
        size = xp.einsum("cl...,l...->cl...", comp_l, xp.abs(du)).max(axis=1)  # [C, ...]
        cap = STEP_CAP / xp.maximum(size, STEP_CAP)
        slope = xp.einsum("cl...,l...->c...", comp_l, g_z * dz)
        chosen = xp.zeros_like(cap)
        found = xp.zeros(cap.shape, dtype=bool)
        for t in ladder:
            trial = cap * t
            scale_l = xp.einsum("cl...,c...->l...", comp_l, trial)
            dphi = _delta_phi_ray(
                x_held, p, anchor, mask, n_tilde, eff_t, total_binder, held, comp_l, comp_b,
                scale_l * dz, scale_l * du, xp=xp,
            )
            ok = (dphi <= ARMIJO * trial * slope) & ~found
            chosen = xp.where(ok, trial, chosen)
            found = found | ok
        span = _form_span(
            xp.einsum("bfl...,l...->bf...", n_tilde, dz), mask, comp_b, total_binder, xp=xp
        )
        chosen = xp.where((size <= FULL_STEP) & (span <= FULL_STEP_FORM_SPAN), 1.0, chosen)
        return u + xp.einsum("cl...,c...->l...", comp_l, chosen) * du

    def run_ray(u_init):
        if loop is None:
            u = u_init
            for i in range(steps):
                u = step_ray(i, u)
            return u
        return loop(0, steps, step_ray, u_init)

    if loop is None:
        return run_ray(ray_pre["u0"])
    import jax

    return jax.lax.cond(xp.any(ray_pre["comp_use_ray"]), run_ray, run_std, ray_pre["u0"])


def newton_ligands(total_ligand, total_binder, log_beta, counts, present, held, comp_l, comp_b,
                   *, steps=NEWTON_STEPS, vertices=None, xp):
    """ln x [L, ...] after `steps` iterations of the dual Newton (module docstring), from the
    start ln(max(T_L - floor_L, TINY)) at held ligands and ln T_L elsewhere. Every argument is
    already masked: total_binder is 0 where a binder is not held, held [L, ...] marks the held
    ligands, comp_l [C, L, ...] and comp_b [C, B, ...] are the connected sets' one-hots."""
    floor_pre = _floor_precomp(total_ligand, total_binder, log_beta, counts, present, held, xp=xp)
    vm = (
        None
        if vertices is None
        else _vertex_margins(total_ligand, total_binder, counts, present, vertices, held, xp=xp)
    )
    return _newton_solve(
        total_ligand, total_binder, log_beta, counts, present, held, comp_l, comp_b,
        floor_pre=floor_pre, vm=vm, steps=steps, xp=xp,
    )


def _projected_converged(x, p, total_binder, present, held, vm, *, xp):
    """Lean BindingReleaseBounds.projected_balance check across every allowed vertex ray v:
    |sum_l w_vl x_l + sum_b T_b slack_b(u, w_v) - M_v| <= RESIDUAL_RTOL * max(M_v, 0)."""
    cleared = vm["cleared"]
    allowed = vm["allowed"]
    projected = vm["projected"]
    lowest_v = vm["lowest_v"]
    ray_margins = vm["ray_margins"]
    slack_n = xp.where(present[None], xp.maximum(projected - lowest_v[:, :, None], 0.0), 0.0)
    slack = xp.einsum("bf...,vbf->vb...", p, slack_n)  # [V, B, ...]
    free_proj = xp.einsum("vl,l...->v...", cleared, xp.where(held, x, 0.0))  # [V, ...]
    bound_proj = xp.einsum("b...,vb...->v...", total_binder, slack)  # [V, ...]
    lhs = free_proj + bound_proj
    tol = RESIDUAL_RTOL * xp.maximum(ray_margins, 0.0)
    ok = xp.isfinite(lhs) & (xp.abs(lhs - ray_margins) <= tol)
    return xp.all(xp.where(allowed, ok, True), axis=0)


def _dot_sum3(a, b, *, xp):
    """3-fold accurate dot product sum_m a[m] * b[m] (Ogita-Rump-Oishi Dot2/Sum3).

    Uses Dekker TwoProd + 2 passes of Knuth VecSum in O(M) operations (159-bit intermediate
    precision, exact sign up to ~1e31 cancellation) without O(M^2) unrolling or XLA barriers."""
    m = a.shape[0]
    if m == 0:
        return xp.zeros(a.shape[1:], dtype=a.dtype)
    p, e = _two_prod_fast(a, b, xp=xp)
    if m == 1:
        return p[0] + e[0]
    all_fin = xp.all(xp.isfinite(p), axis=0)
    safe_p = xp.where(all_fin[None], p, 0.0)
    safe_e = xp.where(all_fin[None], e, 0.0)
    vals = [safe_p[k] for k in range(m)]
    vals.append(xp.sum(safe_e, axis=0))
    n = len(vals)
    for _ in range(2):
        for i in range(n - 1):
            s, r = _two_sum_fast(vals[i + 1], vals[i], xp=xp)
            vals[i + 1] = s
            vals[i] = r
    res = vals[0]
    for i in range(1, n):
        res = res + vals[i]
    if xp is np:
        with np.errstate(invalid="ignore", over="ignore"):
            fallback = xp.sum(p, axis=0)
    else:
        fallback = xp.sum(p, axis=0)
    return xp.where(all_fin & xp.isfinite(res), res, fallback)


def _congruent_frame_impl(u, total_ligand, total_binder, log_beta, counts, present, held, comp_l,
                          *, xp):
    """Build the anchor-congruence frame (A_held, dn_tilde, E, comp_z, col_held, p, d_log) once
    outside fori_loop using compensated form scores and exact dyadic stoichiometric offsets."""
    nb, nf, nl = counts.shape
    tail = u.shape[1:]
    shape = (1,) * len(tail)
    lb = log_beta.reshape((nb, nf) + shape)
    mask = present.reshape((nb, nf) + shape)
    u_fin = xp.where(held & xp.isfinite(u), u, 0.0)
    _, _, p, d_log = _forms_dd_log(u_fin, lb, counts, mask, xp=xp)
    x_held = xp.where(held & xp.isfinite(u), xp.exp(u_fin), 0.0)
    basis = _stop_grad(
        _congruence_basis(x_held, total_binder, p, counts, present, held, xp=xp), xp
    )
    a_held = xp.where(held[:, None], basis, 0.0)
    abs_a = xp.abs(a_held)
    comp_z = (xp.sum(comp_l[:, :, None] * abs_a[None], axis=1) > 0.0).astype(u.dtype)
    col_held = xp.sum(held.astype(u.dtype)[:, None] * abs_a, axis=0) > 0.0
    idx = xp.argmax(p, axis=1)
    anchor = xp.arange(nf).reshape((1, nf) + shape) == idx[:, None]
    c_bfl = counts.reshape((nb, nf, nl) + shape)
    anc_n = _stop_grad(xp.sum(anchor.astype(u.dtype)[:, :, None] * c_bfl, axis=1), xp)
    c_bj = _stop_grad(xp.sum(anc_n[:, :, None] * a_held[None], axis=1), xp)
    dn_raw = c_bfl - anc_n[:, None]
    dn_tilde = _stop_grad(
        xp.where(mask[:, :, None], xp.sum(dn_raw[:, :, :, None] * a_held[None, None], axis=2), 0.0),
        xp,
    )
    coeffs = xp.concatenate((c_bj, -a_held), axis=0)
    totals = xp.concatenate(
        (
            xp.broadcast_to(total_binder[:, None], (nb, nl) + tail),
            xp.broadcast_to(total_ligand[:, None], (nl, nl) + tail),
        ),
        axis=0,
    )
    e_exact = _dot_sum3(coeffs, totals, xp=xp)
    if xp is np:
        offset = e_exact
    else:
        e_lin = xp.sum(total_binder[:, None] * c_bj, axis=0) - xp.sum(
            a_held * total_ligand[:, None], axis=0
        )
        offset = _barrier(
            _stop_grad(e_exact, xp) + _barrier(e_lin - _stop_grad(e_lin, xp), xp), xp
        )
    return dict(
        a_held=a_held,
        dn_tilde=dn_tilde,
        offset=offset,
        comp_z=comp_z,
        col_held=col_held,
        mask=mask,
        p=p,
        d_log=d_log,
    )


def _congruent_frame(u, total_ligand, total_binder, log_beta, counts, present, held, comp_l, *, xp):
    """Build the anchor-congruence frame (A_held, dn_tilde, E, comp_z, col_held, p, d_log) once
    outside fori_loop using compensated form scores and exact dyadic stoichiometric offsets."""
    return _congruent_frame_impl(
        u, total_ligand, total_binder, log_beta, counts, present, held, comp_l, xp=xp
    )


def _delta_log_p_batch(p, d_log, mask, r_unit, scale_b, *, xp):
    """Cancellation-free Delta ln P [K, B, ...] for K step scales `scale_b [K, B, ...]` along
    per-form log shift `r_unit [B, F, ...]`, using double-where AD-safe log1p/logsumexp."""
    shape = (1,) * (p.ndim - 2)
    cur = xp.argmax(p, axis=1)
    anc_cur = xp.arange(p.shape[1]).reshape((1, p.shape[1]) + shape) == cur[:, None]
    r_cur_u = xp.sum(anc_cur.astype(p.dtype) * r_unit, axis=1)
    other = mask & ~anc_cur
    r_rel_u = xp.where(other, r_unit - r_cur_u[:, None], 0.0)
    q_keep = mask & ~xp.isneginf(d_log)
    d_log_s = xp.where(q_keep, d_log, 0.0)
    sb_k = scale_b[:, :, None]
    r_k = sb_k * r_unit[None]
    r_cur_k = scale_b * r_cur_u[None]
    r_rel_k = sb_k * r_rel_u[None]
    r_max = xp.max(xp.where(mask[None], r_rel_k, -xp.inf), axis=2)
    small_r = r_max <= 50.0
    safe_r = xp.where(other[None] & small_r[:, :, None], r_rel_k, 0.0)
    s_val = xp.sum(xp.where(other[None], p[None] * xp.expm1(safe_r), 0.0), axis=2)
    use_log1p = small_r & (s_val > -1.0 + 1e-12)
    delta_small = r_cur_k + xp.log1p(xp.where(use_log1p, s_val, 0.0))
    q_k = xp.where(q_keep[None], d_log_s[None] + r_k, -xp.inf)
    q_max = xp.max(q_k, axis=2)
    q_fin = xp.isfinite(q_max)
    safe_qmax = xp.where(q_fin, q_max, 0.0)
    big_keep = q_keep[None] & ~use_log1p[:, :, None] & q_fin[:, :, None]
    q_shift = xp.where(big_keep, xp.where(q_keep[None], q_k, 0.0) - safe_qmax[:, :, None], 0.0)
    sum_big = xp.sum(xp.where(big_keep, xp.exp(q_shift), 0.0), axis=2)
    pos_big = ~use_log1p & q_fin & (sum_big > 0.0)
    delta_big = safe_qmax + xp.log(xp.where(pos_big, sum_big, 1.0))
    return xp.where(use_log1p, delta_small, xp.where(pos_big, delta_big, xp.inf))


def _delta_phi_congruent_batch(x_held, p, d_log, mask, dn_tilde, offset, total_binder, held,
                               comp_l, comp_z, comp_b, dz_unit, du_unit, trials_c, *, xp):
    """Cancellation-free Phi(u + scale * du_unit) - Phi(u) [K, C, ...] for Newton steps
    (|du_k| <= STEP_CAP), evaluated in one vectorized batch with zero _forms calls."""
    r_unit = xp.where(mask, xp.sum(dn_tilde * dz_unit[None, None], axis=2), 0.0)
    off_dz = xp.sum(comp_z * (offset * dz_unit)[None], axis=1)
    scale_l = xp.sum(trials_c[:, :, None] * comp_l[None], axis=1)
    scale_b = xp.sum(trials_c[:, :, None] * comp_b[None], axis=1)
    du_k = scale_l * du_unit[None]
    lig_free = xp.where(held[None], x_held[None] * xp.expm1(xp.where(held[None], du_k, 0.0)), 0.0)
    delta_log_p = _delta_log_p_batch(p, d_log, mask, r_unit, scale_b, xp=xp)
    binder = xp.where(total_binder[None] > 0.0, total_binder[None] * delta_log_p, 0.0)
    return (
        xp.sum(comp_l[None] * lig_free[:, None], axis=2)
        + trials_c * off_dz[None]
        + xp.sum(comp_b[None] * binder[:, None], axis=2)
    )


def _log_sum_dom(logs, qs, *, xp):
    """(logsumexp, softmax-dominant exponent, valid) along axis 0 for positive-weight log terms."""
    m = xp.max(logs, axis=0)
    ok = xp.isfinite(m)
    sm = xp.where(ok, m, 0.0)
    valid = ok[None] & xp.isfinite(logs)
    w = xp.where(valid, xp.exp(xp.where(valid, logs - sm[None], 0.0)), 0.0)
    ws = xp.sum(w, axis=0)
    has = ok & (ws > 0.0)
    l_sum = xp.where(has, sm + xp.log(xp.where(has, ws, 1.0)), -xp.inf)
    q_dom = xp.where(has, xp.sum(w * qs, axis=0) / xp.where(has, ws, 1.0), 0.0)
    return l_sum, q_dom, has & (q_dom > 0.0)


def _congruent_log_jump_impl(u_in, total_binder, held, frame, *, xp):
    """Guarded column-wise 1D log-asymptotic jump outside fori_loop, wrapped in _stop_grad.
    Returns (u_jumped, d_log_jumped) with d_log shifted consistently along the exact dyadic rays."""
    a_held = frame["a_held"]
    dn_tilde = frame["dn_tilde"]
    col_held = frame["col_held"]
    mask = frame["mask"]
    nb, nf, nl = dn_tilde.shape[:3]
    tail = u_in.shape[1:]
    shape = (1,) * len(tail)
    u = _stop_grad(u_in, xp)
    d_log = _stop_grad(frame["d_log"], xp)
    p = _stop_grad(frame["p"], xp)
    tb = _stop_grad(total_binder, xp)
    off_s = _stop_grad(frame["offset"], xp)
    tb_pos = (tb > 0.0)[:, None]
    log_tb = xp.log(xp.where(tb > 0.0, tb, 1.0))[:, None]
    jump_t = xp.asarray((1.0, 0.5, 0.25, 0.125), dtype=u.dtype)
    jump_t_node = jump_t.reshape((4,) + shape)
    jump_t_b = xp.broadcast_to(jump_t.reshape((4, 1) + shape), (4, nb) + tail)
    jump_idx = xp.arange(4).reshape((4,) + shape)

    for j in reversed(range(nl)):
        a_col = a_held[:, j]
        dn_col = dn_tilde[:, :, j]
        e_j = off_s[j]
        u_fin = xp.isfinite(u)
        f_pos = held & u_fin & (a_col > 0.0)
        f_neg = held & u_fin & (a_col < 0.0)
        f_pos_log = xp.where(
            f_pos, xp.log(xp.where(f_pos, a_col, 1.0)) + xp.where(f_pos, u, 0.0), -xp.inf
        )
        f_neg_log = xp.where(
            f_neg, xp.log(xp.where(f_neg, -a_col, 1.0)) + xp.where(f_neg, u, 0.0), -xp.inf
        )
        d_fin = mask & tb_pos & xp.isfinite(d_log)
        b_pos = d_fin & (dn_col > 0.0)
        b_neg = d_fin & (dn_col < 0.0)
        b_pos_log = xp.where(
            b_pos,
            log_tb + xp.where(b_pos, d_log, 0.0) + xp.log(xp.where(b_pos, dn_col, 1.0)),
            -xp.inf,
        )
        b_neg_log = xp.where(
            b_neg,
            log_tb + xp.where(b_neg, d_log, 0.0) + xp.log(xp.where(b_neg, -dn_col, 1.0)),
            -xp.inf,
        )
        pos_logs = xp.concatenate((f_pos_log, b_pos_log.reshape((nb * nf,) + tail)), axis=0)
        pos_qs = xp.concatenate(
            (xp.where(f_pos, a_col, 0.0), xp.where(b_pos, dn_col, 0.0).reshape((nb * nf,) + tail)),
            axis=0,
        )
        neg_logs = xp.concatenate((f_neg_log, b_neg_log.reshape((nb * nf,) + tail)), axis=0)
        neg_qs = xp.concatenate(
            (
                xp.where(f_neg, -a_col, 0.0),
                xp.where(b_neg, -dn_col, 0.0).reshape((nb * nf,) + tail),
            ),
            axis=0,
        )
        l_p, q_p, has_p = _log_sum_dom(pos_logs, pos_qs, xp=xp)
        l_n, q_n, has_n = _log_sum_dom(neg_logs, neg_qs, xp=xp)
        has_both = has_p & has_n
        sl_p = xp.where(has_p, l_p, 0.0)
        sl_n = xp.where(has_n, l_n, 0.0)
        d_bal = xp.where(has_both, (sl_n - sl_p) / xp.where(has_both, q_p + q_n, 1.0), 0.0)
        e_pos = e_j > 0.0
        e_neg = e_j < 0.0
        d_ep = xp.where(
            has_n & e_pos,
            (sl_n - xp.log(xp.where(e_pos, e_j, 1.0))) / xp.where(has_n, q_n, 1.0),
            0.0,
        )
        d_en = xp.where(
            has_p & e_neg,
            (xp.log(xp.where(e_neg, -e_j, 1.0)) - sl_p) / xp.where(has_p, q_p, 1.0),
            0.0,
        )
        cand_pos = xp.where(has_both, xp.minimum(d_bal, d_ep), xp.where(has_n, d_ep, 0.0))
        cand_neg = xp.where(has_both, xp.maximum(d_bal, d_en), xp.where(has_p, d_en, 0.0))
        cand_zero = xp.where(has_both, d_bal, 0.0)
        delta = xp.where(e_pos, cand_pos, xp.where(e_neg, cand_neg, cand_zero))
        use_jump = col_held[j] & xp.isfinite(delta) & (xp.abs(delta) > 1.0)
        a_max = xp.max(xp.abs(a_col), axis=0)
        d_cap = 500.0 / xp.maximum(a_max, TINY_mM)
        delta = xp.where(use_jump, xp.clip(delta, -d_cap, d_cap), 0.0)
        x_held = xp.where(held & u_fin, xp.exp(xp.where(held & u_fin, u, 0.0)), 0.0)
        du_k = jump_t_node[:, None] * (delta[None] * a_col)[None]
        big_du = held[None] & (du_k > 50.0)
        lig_free = xp.where(
            big_du,
            xp.exp(xp.where(big_du, u[None] + du_k, 0.0)) - x_held[None],
            xp.where(
                held[None], x_held[None] * xp.expm1(xp.where(held[None] & ~big_du, du_k, 0.0)), 0.0
            ),
        )
        r_unit = xp.where(mask, dn_col * delta[None, None], 0.0)
        delta_lp = _delta_log_p_batch(p, d_log, mask, r_unit, jump_t_b, xp=xp)
        binder = xp.where(tb[None] > 0.0, tb[None] * delta_lp, 0.0)
        dphi_sum = (
            xp.sum(lig_free, axis=1) + jump_t_node * (e_j * delta)[None] + xp.sum(binder, axis=1)
        )
        ok_k = xp.isfinite(dphi_sum) & (dphi_sum < 0.0)
        any_ok = use_jump & xp.any(ok_k, axis=0)
        first_idx = xp.argmax(ok_k, axis=0)
        pick = (jump_idx == first_idx[None]).astype(u.dtype)
        chosen = xp.where(any_ok, xp.sum(pick * jump_t_node, axis=0) * delta, 0.0)
        u = u + chosen[None] * a_col
        d_log, p = _log_probs_basic(
            xp.where(
                mask,
                xp.where(mask & xp.isfinite(d_log), d_log, 0.0) + dn_col * chosen[None, None],
                -xp.inf,
            ),
            mask,
            xp=xp,
        )
    du_jump = _stop_grad(u - _stop_grad(u_in, xp), xp)
    return u_in + du_jump, _stop_grad(d_log, xp)


def _congruent_newton_impl(u_base, d_log_base, mask, a_held, dn_tilde, offset, comp_z, col_held,
                           total_binder, held, comp_l, comp_b, *, xp):
    """16 branchless cancellation-free congruent Newton steps (0 conds, 0 barriers, 0 Veltkamp)."""
    nl = u_base.shape[0]
    tail = u_base.shape[1:]
    shape = (1,) * len(tail)
    eye = xp.eye(nl, dtype=u_base.dtype).reshape((nl, nl) + shape)
    both_z = col_held[:, None] & col_held[None, :]
    c_shape = (1,) * (1 + len(tail))
    ladder_arr = xp.asarray([0.5**k for k in range(LINE_STEPS)], dtype=u_base.dtype).reshape(
        (LINE_STEPS,) + c_shape
    )
    ladder_idx = xp.arange(LINE_STEPS).reshape((LINE_STEPS,) + c_shape)
    d_log_fin = mask & xp.isfinite(d_log_base)
    d_log_safe = xp.where(d_log_fin, d_log_base, 0.0)

    def step_congruent(_, z):
        u = u_base + xp.sum(a_held * z[None], axis=1)
        score = xp.where(d_log_fin, d_log_safe + xp.sum(dn_tilde * z[None, None], axis=2), -xp.inf)
        d_log, p = _log_probs_basic(score, mask, xp=xp)
        x_held = xp.where(held, xp.exp(xp.where(held, u, 0.0)), 0.0)
        mean_z, cov_z, _ = _moments_general(p, dn_tilde, xp=xp)
        g_z = xp.where(
            col_held,
            xp.sum(a_held * x_held[:, None], axis=0)
            + xp.sum(total_binder[:, None] * mean_z, axis=0)
            + offset,
            0.0,
        )
        x_hess = xp.sum(a_held[:, :, None] * x_held[:, None, None] * a_held[:, None, :], axis=0)
        b_hess = xp.sum(total_binder[:, None, None] * cov_z, axis=0)
        h_z = _stop_grad(xp.where(both_z, x_hess + b_hess, eye), xp)
        dz = xp.where(col_held, -_spd_solve_checked(h_z, g_z, xp=xp)[0], 0.0)
        dz_s = _stop_grad(dz, xp)
        du_s = xp.sum(a_held * dz_s[None], axis=1)
        size = xp.max(comp_l * xp.abs(du_s)[None], axis=1)
        cap = STEP_CAP / xp.maximum(size, STEP_CAP)
        slope = xp.sum(comp_z * (_stop_grad(g_z, xp) * dz_s)[None], axis=1)
        trials_c = cap[None] * ladder_arr
        dphi_k = _delta_phi_congruent_batch(
            _stop_grad(x_held, xp), _stop_grad(p, xp), _stop_grad(d_log, xp), mask, dn_tilde,
            _stop_grad(offset, xp), _stop_grad(total_binder, xp), held, comp_l, comp_z,
            comp_b, dz_s, du_s, trials_c, xp=xp,
        )
        ok_k = dphi_k <= ARMIJO * trials_c * slope[None]
        any_ok = xp.any(ok_k, axis=0)
        first_idx = xp.argmax(ok_k, axis=0)
        pick = (ladder_idx == first_idx[None]).astype(cap.dtype)
        chosen = xp.where(any_ok, xp.sum(pick * trials_c, axis=0), 0.0)
        span = _form_span(
            xp.sum(dn_tilde * dz_s[None, None], axis=2), mask, comp_b, _stop_grad(total_binder, xp),
            xp=xp,
        )
        chosen = _stop_grad(
            xp.where((size <= FULL_STEP) & (span <= FULL_STEP_FORM_SPAN), 1.0, chosen), xp
        )
        return z + xp.sum(comp_z * chosen[:, None], axis=0) * dz

    z0 = xp.zeros_like(u_base)
    loop = _jax_loop(xp)
    if loop is None:
        z = z0
        for i in range(CONGRUENT_STEPS):
            z = step_congruent(i, z)
    else:
        z = loop(0, CONGRUENT_STEPS, step_congruent, z0)
    return u_base + xp.sum(a_held * z[None], axis=1)


@functools.lru_cache(maxsize=1)
def _jax_congruent_kernels():
    """Lazily compiled shared JAX subcomputations so multi-pass refinement and multi-stage worlds
    compile congruent Newton and the gated refinement branch once per shape instead of duplicating
    HLO across passes or RK stages."""
    import jax
    import jax.numpy as jnp

    newton_j = jax.jit(lambda *a: _congruent_newton_impl(*a, xp=jnp))
    refine_full_j = jax.jit(lambda *a: _congruent_refine_impl(*a, do_refine=True, xp=jnp))
    refine_check_j = jax.jit(lambda *a: _congruent_refine_impl(*a, do_refine=False, xp=jnp))
    return newton_j, refine_full_j, refine_check_j


def _congruent_log_jump(u_in, total_binder, held, frame, *, xp):
    """Guarded column-wise 1D log-asymptotic jump outside fori_loop, wrapped in _stop_grad."""
    return _congruent_log_jump_impl(u_in, total_binder, held, frame, xp=xp)


def _congruent_pass(u_in, total_ligand, total_binder, log_beta, counts, present, held, comp_l,
                    comp_b, *, with_jump=True, xp):
    """One anchor-congruence macro-pass: build frame, optional guarded log-domain jump, then 16
    branchless cancellation-free congruent Newton steps (0 conds, 0 barriers, 0 Veltkamp)."""
    u_anc = _stop_grad(u_in, xp)
    frame = _congruent_frame(
        u_anc, total_ligand, total_binder, log_beta, counts, present, held, comp_l, xp=xp
    )
    if with_jump:
        u_jumped, d_log_base = _congruent_log_jump(u_anc, total_binder, held, frame, xp=xp)
        u_base = _stop_grad(u_jumped, xp)
    else:
        u_base = u_anc
        d_log_base = frame["d_log"]
    if xp is np:
        return _congruent_newton_impl(
            u_base, d_log_base, frame["mask"], frame["a_held"], frame["dn_tilde"], frame["offset"],
            frame["comp_z"], frame["col_held"], total_binder, held, comp_l, comp_b, xp=np,
        )
    return _jax_congruent_kernels()[0](
        u_base, d_log_base, frame["mask"], frame["a_held"], frame["dn_tilde"], frame["offset"],
        frame["comp_z"], frame["col_held"], total_binder, held, comp_l, comp_b,
    )


def _congruent_refine_impl(u_in, sl_in, sb_in, ok_in, log_beta, counts, present, held, comp_l,
                           comp_b, floor_pre, vm, finite, need_check, need_refine, *, do_refine,
                           xp):
    """Gated post-loop anchor-congruence refinement (2 unrolled macro-passes) and stopping test."""
    if do_refine:
        u_masked = _stop_grad(xp.where(need_refine[None] & xp.isfinite(u_in), u_in, 0.0), xp)
        sl_masked = xp.where(need_refine[None], sl_in, 1.0)
        sb_masked = xp.where(need_refine[None], sb_in, 0.0)
        u_1 = _congruent_pass(
            u_masked, _stop_grad(sl_masked, xp), _stop_grad(sb_masked, xp),
            _stop_grad(log_beta, xp), counts, present, held, comp_l, comp_b,
            with_jump=True, xp=xp,
        )
        u_2 = _congruent_pass(
            u_1, sl_masked, sb_masked, log_beta, counts, present, held, comp_l, comp_b,
            with_jump=False, xp=xp,
        )
        u_out = xp.where(need_refine[None], u_2, u_in)
    else:
        u_out = u_in
    ok_c = _congruent_converged(
        _stop_grad(u_out, xp), _stop_grad(sl_in, xp), _stop_grad(sb_in, xp),
        _stop_grad(log_beta, xp), counts, present, held, comp_l,
        floor_pre=floor_pre, vm=vm, xp=xp,
    )
    ok_out = xp.where(need_check, finite & ok_c, ok_in)
    return u_out, ok_out


def _congruent_converged(u, total_ligand, total_binder, log_beta, counts, present, held, comp_l, *,
                         floor_pre=None, vm=None, xp):
    """Cancellation-free congruent stopping test for ill-conditioned/strong-binding solves.

    Rebuilds the congruence frame at u and requires standard residual + projected-balance checks
    alongside well-conditioned congruent Hessian H_z, finite positive x > 0, |du_f| <= rtol, and
    |g_z| <= rtol * S_z in every held congruence coordinate."""
    if floor_pre is None:
        floor_pre = _floor_precomp(
            total_ligand, total_binder, log_beta, counts, present, held, xp=xp
        )
    nl = u.shape[0]
    shape = (1,) * (u.ndim - 1)
    frame = _congruent_frame(
        u, total_ligand, total_binder, log_beta, counts, present, held, comp_l, xp=xp
    )
    a_held = frame["a_held"]
    dn_tilde = frame["dn_tilde"]
    offset = frame["offset"]
    col_held = frame["col_held"]
    p = frame["p"]
    u_fin = xp.isfinite(u)
    x = xp.where(u_fin, xp.exp(xp.where(u_fin, u, 0.0)), xp.nan)
    x_held = xp.where(held & u_fin, xp.exp(xp.where(held & u_fin, u, 0.0)), 0.0)
    g_l, scale_l = _residual_from_state(
        x, p, total_ligand, total_binder, counts, held, floor_pre, xp=xp
    )
    good_l = xp.all(xp.where(held, u_fin & (xp.abs(g_l) <= RESIDUAL_RTOL * scale_l), True), axis=0)
    mean_z, cov_z, _ = _moments_general(p, dn_tilde, xp=xp)
    g_z = xp.where(
        col_held,
        xp.sum(a_held * x_held[:, None], axis=0)
        + xp.sum(total_binder[:, None] * mean_z, axis=0)
        + offset,
        0.0,
    )
    s_z = xp.where(
        col_held,
        xp.sum(xp.abs(a_held) * x_held[:, None], axis=0)
        + xp.sum(total_binder[:, None] * xp.sum(p[:, :, None] * xp.abs(dn_tilde), axis=1), axis=0)
        + xp.abs(offset),
        0.0,
    )
    eye = xp.eye(nl, dtype=u.dtype).reshape((nl, nl) + shape)
    both_z = col_held[:, None] & col_held[None, :]
    x_hess = xp.sum(a_held[:, :, None] * x_held[:, None, None] * a_held[:, None, :], axis=0)
    b_hess = xp.sum(total_binder[:, None, None] * cov_z, axis=0)
    h_z = xp.where(both_z, x_hess + b_hess, eye)
    dz_f, ill_hz = _spd_solve_checked(h_z, g_z, xp=xp)
    du_f = xp.sum(a_held * (-xp.where(col_held, dz_f, 0.0))[None], axis=1)
    good_u = xp.all(
        xp.where(
            held,
            u_fin & (x > 0.0) & xp.isfinite(du_f) & (xp.abs(du_f) <= RESIDUAL_RTOL),
            True,
        ),
        axis=0,
    )
    good_z = xp.all(
        xp.where(col_held, xp.isfinite(g_z) & (xp.abs(g_z) <= RESIDUAL_RTOL * s_z), True),
        axis=0,
    )
    ok = good_l & ~ill_hz & good_u & good_z
    if vm is not None:
        margin = xp.min(xp.where(vm["allowed"], vm["norm_margins"], xp.inf), axis=0)
        jointly = xp.where(xp.any(held, axis=0), margin > 0, True)
        ok = ok & jointly & _projected_converged(x, p, total_binder, present, held, vm, xp=xp)
    return ok


def free_ligands(total_ligand, total_binder, log_beta, counts, present, held, comp_l, comp_b,
                 k_mM=None, *, path="newton", steps=NEWTON_STEPS, vertices=None, xp):
    """(ln x [L, ...] in ln mM, valid [...]): the closure's free ligands from the totals (mM).

    path "b4" (one ligand; every binder one one-step form, k_mM [B] its K): B4's free_proton, bit
    for bit; path "newton": newton_ligands. valid where every input is finite, every binder total
    is nonnegative, and |g_L| <= RESIDUAL_RTOL A_L at every held ligand; with the network's margin
    `vertices` (path "newton"), also where the joint margin t* > 0 (amendment C4) and every
    allowed vertex ray meets its cancellation-free projected balance within RESIDUAL_RTOL."""
    finite = (
        xp.all(xp.isfinite(total_ligand), axis=0)
        & xp.all(xp.isfinite(total_binder) & (total_binder >= 0), axis=0)
    )
    safe_l = xp.where(xp.isfinite(total_ligand), total_ligand, 1.0)
    safe_b = xp.where(xp.isfinite(total_binder) & (total_binder >= 0), total_binder, 0.0)
    if path == "b4":
        k = k_mM.reshape(k_mM.shape + (1,) * (safe_b.ndim - 1))
        h, ok = b4.free_proton(safe_l[0], safe_b, k, xp=xp)
        u = xp.where(held, xp.log(h)[None], xp.log(xp.maximum(safe_l, TINY_mM)))
        return u, finite & xp.where(held[0], ok, True)
    floor_pre = _floor_precomp(safe_l, safe_b, log_beta, counts, present, held, xp=xp)
    vm = (
        None
        if vertices is None
        else _vertex_margins(safe_l, safe_b, counts, present, vertices, held, xp=xp)
    )
    u = _newton_solve(
        safe_l, safe_b, log_beta, counts, present, held, comp_l, comp_b,
        floor_pre=floor_pre, vm=vm, steps=steps, xp=xp,
    )
    x = xp.exp(u)
    _, _, p = _forms(u, log_beta, counts, present, xp=xp)
    g, scale = _residual_from_state(x, p, safe_l, safe_b, counts, held, floor_pre, xp=xp)
    good = xp.isfinite(u) & (xp.abs(g) <= RESIDUAL_RTOL * scale)
    converged = xp.all(xp.where(held, good, True), axis=0)
    any_held = xp.any(held, axis=0)
    if vm is None:
        ok_0 = finite & converged
        domain_ok = xp.all(xp.where(held, floor_pre["room"] > 0.0, True), axis=0)
    else:
        margin = xp.min(xp.where(vm["allowed"], vm["norm_margins"], xp.inf), axis=0)
        jointly = xp.where(any_held, margin > 0, True)
        proj_ok = _projected_converged(x, p, safe_b, present, held, vm, xp=xp)
        ok_0 = finite & converged & jointly & proj_ok
        domain_ok = jointly

    sh_mean = xp.einsum("bf...,bfl->bl...", p, floor_pre["res_shifted"])
    sh_bound = xp.einsum("b...,bl...->l...", safe_b, sh_mean)
    eff_scale = xp.where(floor_pre["use_floor"], x + sh_bound, scale)
    mean_0 = xp.einsum("bf...,bfl->bl...", p, counts)
    second_0 = xp.einsum("bf...,bfl,bfm->blm...", p, counts, counts)
    cov_0 = second_0 - mean_0[:, :, None] * mean_0[:, None, :]
    nl = u.shape[0]
    shape = (1,) * (u.ndim - 1)
    eye = xp.eye(nl, dtype=u.dtype).reshape((nl, nl) + shape)
    both = held[:, None] & held[None, :]
    h_raw = xp.where(both, xp.einsum("b...,blm...->lm...", safe_b, cov_0) + eye * x[:, None], eye)
    lb = log_beta.reshape(log_beta.shape + shape)
    mask = present.reshape(present.shape + shape)
    u_abs = xp.where(held & xp.isfinite(u), xp.abs(u), 0.0)
    score_scale = xp.max(
        xp.where(mask, xp.abs(lb) + xp.einsum("bfl,l...->bf...", xp.abs(counts), u_abs), 0.0),
        axis=1,
    )
    high_score = xp.any((safe_b > 0.0) & (score_scale > _SCORE_COMP_SCALE), axis=0)
    ill_solve = any_held & (_spd_ill_scale(h_raw, eff_scale, held, xp=xp) | high_score)
    need_check = (finite & domain_ok & ill_solve) if vm is not None else (finite & ill_solve)
    static_skip = isinstance(steps, (int, np.integer)) and int(steps) < NEWTON_STEPS
    step_ok = True if isinstance(steps, (int, np.integer)) else (steps >= NEWTON_STEPS)
    need_refine = finite & domain_ok & ill_solve & step_ok

    if xp is np:
        if not bool(np.any(need_check)):
            return u, ok_0
        return _congruent_refine_impl(
            u, safe_l, safe_b, ok_0, log_beta, counts, present, held, comp_l, comp_b,
            floor_pre, vm, finite, need_check, need_refine, do_refine=not static_skip, xp=np,
        )
    import jax

    _, refine_full_j, refine_check_j = _jax_congruent_kernels()
    refine_j = refine_check_j if static_skip else refine_full_j
    return jax.lax.cond(
        xp.any(need_check),
        lambda args: refine_j(
            args[0], args[1], args[2], args[3], log_beta, counts, present, held,
            comp_l, comp_b, floor_pre, vm, finite, need_check, need_refine,
        ),
        lambda args: (args[0], args[3]),
        (u, safe_l, safe_b, ok_0),
    )


def joint_margin(total_ligand, total_binder, counts, present, vertices, held, *, xp):
    """t* [...] (mM): min over the margin vertices [V, L] of lambda.T - sum_B T_B min_f lambda.n_f
    (module docstring, amendment C4), leaving out each vertex that weighs a ligand not held at the
    node; +inf at a node that holds none."""
    vm = _vertex_margins(total_ligand, total_binder, counts, present, vertices, held, xp=xp)
    return xp.min(xp.where(vm["allowed"], vm["norm_margins"], xp.inf), axis=0)


MARGIN_VERTEX_CAP = 4096  # The most margin vertices a closure may have (the parse refuses more).
MARGIN_COMBINATION_CAP = 200_000  # The most hyperplane combinations the host may enumerate.


def margin_vertices(counts, present, *, vertex_cap=MARGIN_VERTEX_CAP,
                    combination_cap=MARGIN_COMBINATION_CAP):
    """(exact, floats [V, L]): the vertices, inside the ligand simplex, of the arrangement on which
    the joint margin is linear (module docstring), host side and exact in rationals. The hyperplanes
    are lambda.(n_f - n_g) = 0 for every two present forms of a binder, and the simplex's facets
    lambda_L = 0. A vertex is where L - 1 of them meet on the simplex. ValueError past either cap,
    since the enumeration grows fast with the ligands."""
    from fractions import Fraction
    from itertools import combinations

    nb, nf, nl = counts.shape
    if nl == 1:
        exact = [(Fraction(1),)]
        return exact, np.ones((1, 1))
    planes = set()
    for b in range(nb):
        forms = [tuple(int(v) for v in counts[b, f]) for f in range(nf) if present[b, f]]
        for f, g in combinations(forms, 2):
            normal = tuple(a - c for a, c in zip(f, g, strict=True))
            if any(normal):
                scale = math.gcd(*normal)
                lead = next(v for v in normal if v)
                sign = 1 if lead > 0 else -1
                planes.add(tuple(sign * v // scale for v in normal))
    planes |= {tuple(int(i == j) for j in range(nl)) for i in range(nl)}
    planes = sorted(planes)
    if math.comb(len(planes), nl - 1) > combination_cap:
        raise ValueError(
            f"the joint margin's arrangement has {len(planes)} hyperplanes in {nl} ligands: "
            f"{math.comb(len(planes), nl - 1)} combinations, past the cap of {combination_cap}"
        )
    found = set()
    for chosen in combinations(planes, nl - 1):
        rows = [[Fraction(v) for v in plane] + [Fraction(0)] for plane in chosen]
        rows.append([Fraction(1)] * nl + [Fraction(1)])
        solution = _solve_exact(rows, nl)
        if solution is not None and all(v >= 0 for v in solution):
            found.add(solution)
            if len(found) > vertex_cap:
                raise ValueError(
                    f"the joint margin has more than {vertex_cap} vertices in {nl} ligands"
                )
    exact = sorted(found)
    return exact, np.array([[float(v) for v in vertex] for vertex in exact])


def _solve_exact(rows, n):
    """The unique solution of the augmented system `rows` [n x (n + 1)], in rationals, or None."""
    a = [row[:] for row in rows]
    for col in range(n):
        pivot = next((r for r in range(col, n) if a[r][col] != 0), None)
        if pivot is None:
            return None
        a[col], a[pivot] = a[pivot], a[col]
        for r in range(n):
            if r != col and a[r][col] != 0:
                factor = a[r][col] / a[col][col]
                a[r] = [x - factor * y for x, y in zip(a[r], a[col], strict=True)]
    return tuple(a[i][n] / a[i][i] for i in range(n))


def speciation(u, total_binder, log_beta, counts, present, *, xp):
    """(x [L, ...], forms [B, F, ...]) in mM at ln x u: the free ligands and every form's
    concentration (the base first; 0 where a form is absent or a binder is not held)."""
    _, _, p = _forms(u, log_beta, counts, present, xp=xp)
    return xp.exp(u), total_binder[:, None] * p


def free_amounts(ligand_fmol, binder_fmol, volume_pL, log_beta, counts, present, held, comp_l,
                 comp_b, k_mM=None, *, path="newton", steps=NEWTON_STEPS, xp):
    """(free ligands [L, ...], free base forms [B, ...], valid [...]) in fmol: the closure's free
    forms after equilibration, from stored totals in fmol at each node's volume (pL), at whatever
    totals it is given. P1's predictor reads it at the predicted totals (CORE_SEAMS §17, and §19 as
    amended: the general layout only). Rows a node's closure does not hold are meaningless here
    and are left to the caller; binder_fmol must be 0 where a binder is not held."""
    total_ligand, total_binder = ligand_fmol / volume_pL, binder_fmol / volume_pL
    u, valid = free_ligands(total_ligand, total_binder, log_beta, counts, present, held, comp_l,
                            comp_b, k_mM, path=path, steps=steps, xp=xp)
    x, forms = speciation(u, total_binder, log_beta, counts, present, xp=xp)
    return x * volume_pL, forms[:, 0] * volume_pL, valid


def forms_from_free(u, base_mM, log_beta, counts, present, *, xp):
    """Every form's concentration [B, F, ...] from the free ligands and each binder's free base
    form (the read's rows): c_f = c_base exp(ln beta'_f + n_f . u). No solve."""
    shape = (1,) * (u.ndim - 1)
    a = log_beta.reshape(log_beta.shape + shape) + xp.einsum("bfl,l...->bf...", counts, u)
    return xp.where(present.reshape(present.shape + shape), base_mM[:, None] * xp.exp(a), 0.0)


def _entropy_terms(c_mM, log_beta, volume_pL, *, xp):
    """sum of n (ln c - 1 - ln beta') over species, with 0 ln 0 -> 0 (fmol, in units of RT)."""
    safe = xp.where(c_mM > 0, c_mM, 1.0)
    return xp.where(c_mM > 0, c_mM * volume_pL * (xp.log(safe) - 1.0 - log_beta), 0.0)


def booked_terms_pJ(u, total_ligand, total_binder, log_beta, counts, present, held,
                    mu0p_ligand_RT, mu0p_binder_RT, volume_pL, temperature_K, *, xp):
    """(E_c, G*, S_c, S_c defined) per node, pJ (module docstring), at ln x u. total_binder is 0
    where a binder is not held, and only held ligands count. mu0p_*_RT are the rows' standard
    parts in @3's 1 mM frame, mu°/RT - ln c0. S_c is defined where every held total is > 0."""
    rt = 1e-3 * R * temperature_K
    x, forms = speciation(u, total_binder, log_beta, counts, present, xp=xp)
    shape = (1,) * (u.ndim - 1)
    ligands = _entropy_terms(xp.where(held, x, 0.0), 0.0, volume_pL, xp=xp)
    beta = log_beta.reshape(log_beta.shape + shape)
    binders = _entropy_terms(forms, beta, volume_pL, xp=xp)
    e_c = rt * (xp.sum(ligands, axis=0) + xp.sum(binders, axis=(0, 1)))
    lig_t = xp.where(held, total_ligand, 0.0) * volume_pL
    bind_t = total_binder * volume_pL
    standard = xp.einsum("l,l...->...", mu0p_ligand_RT, lig_t) + xp.einsum(
        "b,b...->...", mu0p_binder_RT, bind_t
    )
    rows = xp.concatenate((lig_t, bind_t), axis=0)
    counted = xp.concatenate((held, total_binder > 0), axis=0)
    positive = xp.where(counted, rows > 0, True)
    safe = xp.where(counted & (rows > 0), rows, 1.0)
    ideal = xp.where(counted & (rows > 0), safe * (xp.log(safe / volume_pL) - 1.0), 0.0)
    return e_c, e_c + rt * standard, e_c - rt * xp.sum(ideal, axis=0), xp.all(positive, axis=0)


def booked_change_pJ(u, u_start, ligand_start, ligand_increment, binder_start, binder_increment,
                     log_beta, counts, present, held, member, volume_pL, temperature_K, *, xp):
    """(S_c now less S_c at the start, defined) per node, pJ: the change formed from increments
    (module docstring), every term at the change's scale. u and u_start [L, ...] are the free
    ligands' ln x (mM) now and at the start; ligand_* [L, ...] and binder_* [B, ...] the rows'
    amounts at the start and their stored increments (fmol); held [L, ...] and member [B, ...] the
    closure's rows at each node. Defined where every held ligand's amount is > 0 at both ends, as
    S_c is."""
    rt = 1e-3 * R * temperature_K
    d = xp.where(held, u - u_start, 0.0)
    n_s = xp.where(held, ligand_start, 1.0)
    dn = xp.where(held, ligand_increment, 0.0)
    n = n_s + dn
    b_s = xp.where(member, binder_start, 0.0)
    db = xp.where(member, binder_increment, 0.0)
    # A ligand a node does not hold may sit at ln 0 there, so a binder that is not the node's can
    # carry NaN forms: every binder term is masked to the node's own binders.
    _, log_p, p = _forms(u_start, log_beta, counts, present, xp=xp)
    shift = xp.einsum("bfl,l...->bf...", counts, d)
    moved = xp.log1p(xp.sum(xp.where(p > 0, p * xp.expm1(shift), 0.0), axis=1))
    free = volume_pL * xp.exp(u_start)
    dual = xp.sum(xp.where(held, free * xp.expm1(d) - n * d, 0.0), axis=0)
    dual = dual + xp.sum(xp.where(member, (b_s + db) * moved, 0.0), axis=0)
    totals = xp.sum(xp.where(held, -dn * u_start, 0.0), axis=0)
    totals = totals + xp.sum(xp.where(member, db * log_p, 0.0), axis=0)
    safe = xp.where(held & (n_s > 0), n_s, 1.0)
    ratio = xp.where(held, dn / safe, 0.0)
    ideal = xp.where(held, dn * (xp.log(safe / volume_pL) - 1.0) + n * xp.log1p(ratio), 0.0)
    positive = xp.where(held, (n_s > 0) & (n > 0), True)
    return -rt * (dual + totals + xp.sum(ideal, axis=0)), xp.all(positive, axis=0)


def free_log_sensitivity_block(u, base_free, log_beta, counts, present, held, member, volume_pL,
                               rows, n_species, *, xp):
    """(D [S, S, ...] in 1/fmol, held [S, ...]) at a stage's read: D[i, k] = d ln c_i / d n_k,
    c_i the free form the read writes into species row i (a free ligand, or a binder's free base
    form) and n_k the stored total of row k, the other totals at the node held fixed (the kinds
    owner's K3b, its material term's step bound). The implicit-function derivative of the
    closure's mass balances at the read's free values, per node, in the totals' concentrations:
      - d u / d T_L = H^-1 and d u / d T_B = -H^-1 <n>_B, H the dual's Hessian diag(x) +
        sum_B T_B Cov_B(n) (one block per connected ligand set);
      - ln c_base,B = ln T_B - ln P_B(u), so d ln c_base,B / d T_L = -<n>_B.H^-1 e_L and
        d ln c_base,B / d T_B' = delta_BB' / T_B + <n>_B.H^-1 <n>_B';
      - each divided by the node's volume, for amounts.
    u [L, ...] is ln x (mM) at the held ligands, base_free [B, ...] the free base forms (mM) at the
    held binders (member), whose totals are base_free P_B(u); rows [L + B] the closure's species
    indices, ligands then binders. D is exactly 0 wherever row i or row k is not a closure row at
    the node; held marks the closure's rows on the species axis. The domain is a valid read's: a
    finite u at every held ligand. An empty binder (T_B = 0 at a member node) keeps its row and
    column, whose cross terms are finite, but its own 1/T_B, unbounded there, is left out, as a
    kind's material term leaves out an empty row's own 1/n; D stays finite."""
    n_l = u.shape[0]
    u = xp.where(held, u, 0.0)
    _, log_p, p = _forms(u, log_beta, counts, present, xp=xp)
    total_b = _safe_total_b(base_free, log_p, member, xp=xp)
    hess = _hessian(u, total_b, log_beta, counts, present, held, compensated=False, xp=xp)
    eye = xp.eye(n_l).reshape((n_l, n_l) + (1,) * (u.ndim - 1))
    inverse, ill = _spd_solve_checked(hess, eye * xp.ones_like(hess), xp=xp)
    keep = held[:, None] & held[None, :]
    inverse = xp.where(keep, inverse, 0.0)
    mean = xp.einsum("bf...,bfl->bl...", p, counts)  # [B, L, ...]
    mean = xp.where(member[:, None] & held[None, :], mean, 0.0)
    a = xp.einsum("lm...,bm...->lb...", inverse, mean)  # H^-1 <n>_B
    filled = member & (total_b > 0)
    diag = xp.where(filled, 1.0 / xp.where(filled, total_b, 1.0), 0.0)
    n_b = base_free.shape[0]
    beye = xp.eye(n_b).reshape((n_b, n_b) + (1,) * (u.ndim - 1))
    bb = xp.einsum("bl...,lc...->bc...", mean, a) + beye * diag[:, None]
    if n_l >= 2:
        def congruent_blocks(args):
            u_in, tb_in, p_in, inv0, a0, bb0 = args
            x_h = xp.where(held, xp.exp(u_in), 0.0)
            basis = _congruence_basis(x_h, tb_in, p_in, counts, present, held, xp=xp)
            n_tilde = xp.einsum("bfl,lj...->bfj...", counts, basis)
            mean_z, cov_z, _ = _moments_general(p_in, n_tilde, xp=xp)
            x_hess = xp.einsum("li...,l...,lj...->ij...", basis, x_h, basis)
            b_hess = xp.einsum("b...,blm...->lm...", tb_in, cov_z)
            col_held = xp.einsum("l...,lj...->j...", held.astype(u_in.dtype), xp.abs(basis)) > 0.0
            both_z = col_held[:, None] & col_held[None, :]
            hess_z = xp.where(both_z, x_hess + b_hess, eye)
            inv_z = xp.where(
                both_z, _spd_solve_checked(hess_z, eye * xp.ones_like(hess_z), xp=xp)[0], 0.0
            )
            inv_c = xp.where(keep, xp.einsum("li...,ij...,mj...->lm...", basis, inv_z, basis), 0.0)
            mz = xp.where(member[:, None] & col_held[None, :], mean_z, 0.0)
            zm = xp.einsum("ij...,bj...->ib...", inv_z, mz)
            a_c = xp.einsum("li...,ib...->lb...", basis, zm)
            bb_c = xp.einsum("bi...,ic...->bc...", mz, zm) + beye * diag[:, None]
            return (
                xp.where(ill[None, None], inv_c, inv0),
                xp.where(ill[None, None], a_c, a0),
                xp.where(ill[None, None], bb_c, bb0),
            )

        if xp is np:
            if bool(np.any(ill)):
                inverse, a, bb = congruent_blocks((u, total_b, p, inverse, a, bb))
        else:
            import jax

            inverse, a, bb = jax.lax.cond(
                xp.any(ill),
                congruent_blocks,
                lambda args: (args[3], args[4], args[5]),
                (u, total_b, p, inverse, a, bb),
            )
    top = xp.concatenate((inverse, -a), axis=1)
    bottom = xp.concatenate((-xp.einsum("lb...->bl...", a), bb), axis=1)
    block = xp.concatenate((top, bottom), axis=0) / volume_pL  # [L + B, L + B, ...], 1/fmol
    hold = xp.concatenate((held, member), axis=0)
    block = xp.where(hold[:, None] & hold[None, :], block, 0.0)
    onehot = (rows[:, None] == xp.arange(n_species)[None, :]).astype(float)  # [L + B, S]
    d = xp.einsum("is,ij...,jt->st...", onehot, block, onehot)
    return d, xp.einsum("is,i...->s...", onehot, hold.astype(float)) > 0


def lag_first_order(u, forms, total_binder, drive_ligand, drive_binder, log_beta, counts, present,
                    held, step_matrix, step_from, step_ligand, step_kon, conservation, *, xp):
    """delta ln x_L [L, ...]: the closure's first-order lag behind the binding network (module
    docstring), at ln x u and the forms [B, F, ...] (mM), under drives [L, ...] and [B, ...]
    (mM/s: a ligand row's change enters its free ligand, a binder row's its base form).

    step_matrix [n_species, n_steps]: each unit step's stoichiometry over the species (the free
    ligands, then every binder's forms, binder-major); step_from [n_steps] the reacting form's
    species index, step_ligand [n_steps] its ligand's, step_kon [n_steps] (1/(mM s), 0 for a
    padded step); conservation [n_rows, n_species] (the ligand totals, then the binder totals)."""
    lig, nb, nf = u.shape[0], forms.shape[0], forms.shape[1]
    tail = u.shape[1:]
    x = xp.exp(u)
    conc = xp.concatenate((xp.where(held, x, 0.0), forms.reshape((nb * nf,) + tail)), axis=0)
    live = conc > 0
    flux = step_kon.reshape((-1,) + (1,) * len(tail)) * conc[step_ligand] * conc[step_from]
    lap = xp.einsum("sr,r...,tr->st...", step_matrix, flux, step_matrix)
    # The closure's drift under the drive: du/dt = H^-1 (dT_L - sum_B <n_L>_B dT_B).
    _, _, p = _forms(u, log_beta, counts, present, xp=xp)
    mean = xp.einsum("bf...,bfl->bl...", p, counts)
    drive_free = xp.where(
        held, drive_ligand - xp.einsum("bl...,b...->l...", mean, drive_binder), 0.0
    )
    hess = _hessian(u, total_binder, log_beta, counts, present, held, compensated=False, xp=xp)
    du, ill = _spd_solve_checked(hess, drive_free, xp=xp)
    shift = xp.einsum("bfl,l...->bf...", counts, du) - xp.einsum("bl...,l...->b...", mean, du)[:, None]
    if lig >= 2:
        eye_l = xp.eye(lig, dtype=u.dtype).reshape((lig, lig) + (1,) * len(tail))

        def congruent_du(args):
            u_in, tb_in, p_in, du0, sh0 = args
            x_h = xp.where(held, xp.exp(u_in), 0.0)
            basis = _congruence_basis(x_h, tb_in, p_in, counts, present, held, xp=xp)
            n_tilde = xp.einsum("bfl,lj...->bfj...", counts, basis)
            mean_z, cov_z, anc = _moments_general(p_in, n_tilde, xp=xp)
            x_hess = xp.einsum("li...,l...,lj...->ij...", basis, x_h, basis)
            b_hess = xp.einsum("b...,blm...->lm...", tb_in, cov_z)
            col_held = xp.einsum("l...,lj...->j...", held.astype(u_in.dtype), xp.abs(basis)) > 0.0
            both_z = col_held[:, None] & col_held[None, :]
            hess_z = xp.where(both_z, x_hess + b_hess, eye_l)
            rhs_z = xp.where(
                col_held,
                xp.einsum("lj...,l...->j...", basis, xp.where(held, drive_ligand, 0.0))
                - xp.einsum("bj...,b...->j...", mean_z, drive_binder),
                0.0,
            )
            dz = xp.where(col_held, _spd_solve_checked(hess_z, rhs_z, xp=xp)[0], 0.0)
            du_c = xp.where(held, xp.einsum("lj...,j...->l...", basis, dz), 0.0)
            center_z = xp.einsum("bf...,bfj...->bj...", anc.astype(p_in.dtype), n_tilde)
            dc_z = n_tilde - center_z[:, None]
            dmean_z = xp.einsum("bf...,bfj...->bj...", p_in, dc_z)
            sh_c = xp.einsum("bfj...,j...->bf...", dc_z - dmean_z[:, None], dz)
            return xp.where(ill[None], du_c, du0), xp.where(ill[None, None], sh_c, sh0)

        if xp is np:
            if bool(np.any(ill)):
                du, shift = congruent_du((u, total_binder, p, du, shift))
        else:
            import jax

            du, shift = jax.lax.cond(
                xp.any(ill),
                congruent_du,
                lambda args: (args[3], args[4]),
                (u, total_binder, p, du, shift),
            )
    positive = total_binder > 0
    rel = xp.where(positive, drive_binder / xp.where(positive, total_binder, 1.0), 0.0)
    dform = forms * (shift + rel[:, None])
    drift = xp.concatenate((x * du, dform.reshape((nb * nf,) + tail)), axis=0)
    base = xp.concatenate((drive_binder[:, None], xp.zeros((nb, nf - 1) + tail)), axis=1)
    drive = xp.concatenate(
        (xp.where(held, drive_ligand, 0.0), base.reshape((nb * nf,) + tail)), axis=0
    )
    rhs = xp.where(live, drive - drift, 0.0)
    # Lap y = rhs with M diag(c) y = 0: y0 = (Lap + alpha M^T M)^-1 rhs, then y0 + M^T lambda.
    rows = conservation.shape[0]
    n_s = conc.shape[0]
    alpha = xp.sum(xp.where(live, xp.einsum("ss...->s...", lap), 0.0), axis=0) / xp.maximum(
        xp.sum(live, axis=0), 1
    )
    mtm = xp.einsum("rs,rt->st", conservation, conservation)
    eye = xp.eye(n_s).reshape((n_s, n_s) + (1,) * len(tail))
    both = live[:, None] & live[None, :]
    system = xp.where(both, lap + alpha * mtm.reshape(mtm.shape + (1,) * len(tail)), eye)
    y0 = _dense_solve(system, rhs, xp=xp)
    weighted = conservation.reshape(conservation.shape + (1,) * len(tail)) * conc[None]
    gram = xp.einsum("rs...,ts->rt...", weighted, conservation)
    used = xp.any(weighted != 0, axis=1)
    eye_r = xp.eye(rows).reshape((rows, rows) + (1,) * len(tail))
    gram = xp.where(used[:, None] & used[None, :], gram, eye_r)
    rhs_g = -xp.einsum("rs...,s...->r...", weighted, y0)
    ill_g = _spd_ill(gram, xp=xp)

    def reduced_gram_y(args):
        conc_in, y0_in, y_std = args
        m_t = _reduce_conservation(conservation, conc_in, xp=xp)
        w_t = m_t * conc_in[None]
        g_t = xp.einsum("rs...,ts...->rt...", w_t, m_t)
        used_t = xp.any(w_t != 0, axis=1)
        g_t = xp.where(used_t[:, None] & used_t[None, :], g_t, eye_r)
        rhs_t = xp.where(used_t, -xp.einsum("rs...,s...->r...", w_t, y0_in), 0.0)
        lam_t, _ = _spd_solve_checked(g_t, rhs_t, xp=xp)
        y_t = y0_in + xp.einsum("rs...,r...->s...", m_t, lam_t)
        return xp.where(ill_g[None], y_t, y_std)

    if xp is np:
        if not bool(np.any(ill_g)):
            lam = _dense_solve(gram, rhs_g, xp=np)
            y = y0 + np.einsum("rs,r...->s...", conservation, lam)
        else:
            if bool(np.all(ill_g)):
                y_std = y0
            else:
                gram_safe = np.where(ill_g[None, None], eye_r, gram)
                lam = _dense_solve(gram_safe, np.where(ill_g[None], 0.0, rhs_g), xp=np)
                y_std = y0 + np.einsum("rs,r...->s...", conservation, lam)
            y = reduced_gram_y((conc, y0, y_std))
    else:
        import jax

        gram_safe = xp.where(ill_g[None, None], eye_r, gram)
        lam = _dense_solve(gram_safe, xp.where(ill_g[None], 0.0, rhs_g), xp=xp)
        y_std = y0 + xp.einsum("rs,r...->s...", conservation, lam)
        y = jax.lax.cond(xp.any(ill_g), reduced_gram_y, lambda args: args[2], (conc, y0, y_std))
    return xp.where(held, y[:lig], 0.0)


def _dense_solve(system, rhs, *, xp):
    """system^-1 rhs for [n, n, ...] and [n, ...], node axes last (a batched library solve)."""
    n = rhs.shape[0]
    tail = rhs.shape[1:]
    a = xp.moveaxis(system.reshape((n, n, -1)), -1, 0)
    b = xp.moveaxis(rhs.reshape((n, -1)), -1, 0)[..., None]
    return xp.moveaxis(xp.linalg.solve(a, b)[..., 0], 0, -1).reshape((n,) + tail)


# ---------------------------------------------------------------------------- host-side layout


def network(ligands, binders):
    """The static arrays of one closure (host side, NumPy), from its ligand IDs in layout order
    and its binders: ((binder ID, ((form ID, ((ligand, n), ...), ln beta_f at c0), ...), c0_mM,
    ((ligand, k_on), ...)), ...), each binder's forms base first (counts (), ln beta 0).

    Returns {counts [B, F, L], present [B, F], log_beta [B, F] (the mM frame), step_matrix
    [n_species, n_steps], step_from, step_ligand, step_kon [n_steps], conservation [L + B,
    n_species], path, margin_vertices [V, L]}, with the species the free ligands then every form,
    binder-major, and the unit steps every pair of declared forms that differ by one more of a
    single ligand. path is "b4" for one ligand on binders of one one-step form each, else
    "newton". margin_vertices are the joint margin's (margin_vertices; ValueError past its caps)."""
    lig = {name: k for k, name in enumerate(ligands)}
    width = max(len(forms) for _, forms, _, _ in binders)
    nb, nl = len(binders), len(ligands)
    counts = np.zeros((nb, width, nl))
    present = np.zeros((nb, width), dtype=bool)
    log_beta = np.zeros((nb, width))
    froms, tos, step_lig, kons = [], [], [], []
    for b, (_, forms, c0, kon) in enumerate(binders):
        rates = dict(kon)
        for f, (_, pairs, beta) in enumerate(forms):
            present[b, f] = True
            for ligand, n in pairs:
                counts[b, f, lig[ligand]] = n
            log_beta[b, f] = beta - sum(n for _, n in pairs) * math.log(c0)
        for f in range(len(forms)):
            for g in range(len(forms)):
                step = counts[b, g] - counts[b, f]
                if np.count_nonzero(step) == 1 and step.max() == 1:
                    ligand = int(np.argmax(step))
                    froms.append(nl + b * width + f)
                    tos.append(nl + b * width + g)
                    step_lig.append(ligand)
                    kons.append(rates[ligands[ligand]])
    n_species = nl + nb * width
    matrix = np.zeros((n_species, len(froms)))
    for r, (f, g, ligand) in enumerate(zip(froms, tos, step_lig, strict=True)):
        matrix[ligand, r] -= 1.0
        matrix[f, r] -= 1.0
        matrix[g, r] += 1.0
    conservation = np.zeros((nl + nb, n_species))
    conservation[np.arange(nl), np.arange(nl)] = 1.0
    for b in range(nb):
        for f in range(width):
            if present[b, f]:
                conservation[:nl, nl + b * width + f] = counts[b, f]
                conservation[nl + b, nl + b * width + f] = 1.0
    one_step = nl == 1 and all(
        len(forms) == 2 and tuple(forms[1][1]) == ((ligands[0], 1),) for _, forms, _, _ in binders
    )
    return dict(
        counts=counts, present=present, log_beta=log_beta, step_matrix=matrix,
        step_from=np.asarray(froms, dtype=int), step_ligand=np.asarray(step_lig, dtype=int),
        step_kon=np.asarray(kons, dtype=float), conservation=conservation,
        path="b4" if one_step else "newton",
        margin_vertices=margin_vertices(counts, present)[1],
    )  # fmt: skip


def connected_sets(member, counts):
    """(held [L, N], comp_l [L, L, N], comp_b [L, B, N]) per node, host side: the ligands each
    node's member binders bind, and the connected ligand sets (ligands sharing a binder at the
    node), each a one-hot over ligands and over binders, at most L sets per node."""
    nb, _, nl = counts.shape
    binds = np.any(counts != 0, axis=1)  # [B, L]
    nodes = member.shape[1]
    held = np.zeros((nl, nodes), dtype=bool)
    comp_l = np.zeros((nl, nl, nodes))
    comp_b = np.zeros((nl, nb, nodes))
    for n in range(nodes):
        at = [b for b in range(nb) if member[b, n]]
        parent = list(range(nl))

        def root(k):
            while parent[k] != k:
                k = parent[k]
            return k

        for b in at:
            ligs = np.flatnonzero(binds[b])
            for other in ligs[1:]:
                parent[root(other)] = root(ligs[0])
            held[ligs, n] = True
        sets = sorted({root(k) for k in range(nl) if held[k, n]})
        for c, top in enumerate(sets):
            for k in range(nl):
                if held[k, n] and root(k) == top:
                    comp_l[c, k, n] = 1.0
            for b in at:
                if root(int(np.flatnonzero(binds[b])[0])) == top:
                    comp_b[c, b, n] = 1.0
    return held, comp_l, comp_b


# The law's declaration (CORE_SEAMS §8.2 and §19 as amended): the general closure, run by the
# closure's kind and registered by the law registry's loader from @3's law homes. Its general
# fields beyond version 1's (forms, free_energy, envelope and free_amounts) join when the law
# template's hand-off lands on main (the F owner's e74d3599).
def onto_species(rows, hold, values, n_species, *, xp):
    """(mask [species, node], value [species, node]): the closure's rows (ligand rows, then binder
    rows; `rows` their species indices) placed on the species axis, a host's stage read. mask is
    true where a row is held at the node and value is its value there, 0 elsewhere. The rows are
    distinct species, so each output takes at most one term, an exact placement with no rounding.
    It lives in the kernel, as version 1's arithmetic does, so the kind keeps A7's sum rule."""
    onehot = (rows[:, None] == xp.arange(n_species)[None, :]).astype(float)
    mask = xp.einsum("ks,kn->sn", onehot, hold.astype(float)) > 0
    value = xp.einsum("ks,kn->sn", onehot, xp.where(hold, values, 0.0))
    return mask, value


def binder_totals(forms, *, xp):
    """Each binder's total [B, ...] (mM): the sum of its forms' concentrations [B, F, ...]."""
    return xp.sum(forms, axis=1)


def free_energy_pJ(u, total_ligand, total_binder, log_beta, counts, present, held,
                   mu0p_ligand_RT, mu0p_binder_RT, volume_pL, temperature_K, *, xp):
    """G* per node, pJ: the closure's free-energy term at ln x u (booked_terms_pJ's second part;
    the law's free_energy). Defined wherever the solve is, whatever the totals' signs."""
    return booked_terms_pJ(u, total_ligand, total_binder, log_beta, counts, present, held,
                           mu0p_ligand_RT, mu0p_binder_RT, volume_pL, temperature_K, xp=xp)[1]


# The general form's declarations (CORE_SEAMS §19 as amended; seam F's BindingLaw fields): the
# binders' forms are the species registry's, and its kernels are G*, the envelope's first-order
# lag and P1's free amounts.
LAW = BindingLaw(
    READ_ID,
    ("ligand",),
    free_ligands,
    forms="registry",
    free_energy=free_energy_pJ,
    envelope=lag_first_order,
    free_amounts=free_amounts,
    host="cells.kind.rapid_proton_buffer@1",
    provenance="cited",
    source=Citation(
        "the rapid-equilibrium binding closure: B4's rapid-buffer closure generalised to several "
        "ligands on multi-form binders, by Newton on the speciation's convex dual, with the "
        "first-order lag of its unit-step network as its envelope",
        "docs/CORE_SEAMS_DESIGN.md §5 and §19 (as amended, 18 November 2026); "
        "docs/COMPARTMENT_PH_TRANSFER_DESIGN.md §4",
        "no numbers taken: the law is a form, its constants the species registry's",
    ),
    test="tests/unit/test_rapid_binding_kernel.py::test_the_solve_meets_the_references_at_every_registered_state",
)
