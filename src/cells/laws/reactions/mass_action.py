"""Reversible ideal mass action with rate ratios fixed by standard potentials."""

import math

import jax
import jax.numpy as jnp

from cells.modules import species_sum


def _ovf_mul_jax(t):
    """Linear overflow multiplier returning ``0.0`` for ``t == 0`` and ``±inf`` for ``|t| >= 1``
    using finite factors separated by barriers so XLA never folds ``c * c * c`` into ``inf``."""
    scale = math.ldexp(1.0, 512) if t.dtype == jnp.float64 else math.ldexp(1.0, 64)
    c = jnp.asarray(scale, dtype=t.dtype)
    t1 = jax.lax.optimization_barrier(t * c)
    t2 = jax.lax.optimization_barrier(t1 * c)
    return t2 * c


def _flux_from_logs_impl(forward, reverse, scale_fmol_per_s, *, xp):
    affinity = forward - reverse
    net = (
        scale_fmol_per_s
        * xp.exp(xp.maximum(forward, reverse))
        * (-xp.expm1(-xp.abs(affinity)))
        * xp.sign(affinity)
    )
    return net, affinity


@jax.custom_jvp
def _flux_from_logs_jax(forward, reverse, scale_fmol_per_s):
    return _flux_from_logs_impl(forward, reverse, scale_fmol_per_s, xp=jnp)


@_flux_from_logs_jax.defjvp
def _flux_from_logs_jax_jvp(primals, tangents):
    forward, reverse, scale = primals
    dforward, dreverse, dscale = tangents
    net, affinity = _flux_from_logs_jax(forward, reverse, scale)

    zero = jnp.zeros((), dtype=forward.dtype)
    one = jnp.ones((), dtype=forward.dtype)
    neg_one = -one

    f_ok = (~jnp.isnan(forward)) & (forward != jnp.inf)
    r_ok = (~jnp.isnan(reverse)) & (reverse != jnp.inf)
    pair_ok = f_ok & r_ok & (~jnp.isnan(affinity))
    ok = pair_ok & jnp.isfinite(scale)

    exp_lim = jnp.asarray(
        709.782712893384 if forward.dtype == jnp.float64 else 88.72283172607422,
        dtype=forward.dtype,
    )
    safe_s = jnp.where(ok, scale, zero)
    ef_fin = ok & (forward <= exp_lim)
    er_fin = ok & (reverse <= exp_lim)
    exp_f = jnp.where(ef_fin, jnp.exp(jnp.where(ef_fin, forward, zero)), zero)
    exp_r = jnp.where(er_fin, jnp.exp(jnp.where(er_fin, reverse, zero)), zero)

    sgn_s = jnp.where(safe_s < zero, neg_one, one)
    aff_mask = jnp.where(pair_ok, one, zero)
    daffinity = aff_mask * dforward - aff_mask * dreverse

    # Gate the coupled expm1 differential strictly on |affinity| < 1 (where exp(-|affinity|) > 1/e
    # never underflows/FTZs and expm1 keeps common log shifts cancellation-free) and both one-way
    # rates finite. Away from equilibrium (|affinity| >= 1) or on asymmetric one-way overflow, use
    # the separable differential so d^2J/(dF dR) == 0 exactly and one overflowing side never
    # pollutes the finite opposite side.
    near_eq = ok & (jnp.abs(affinity) < one)
    ge = affinity >= zero
    sgn_a = jnp.where(ge, one, neg_one)

    pos_arg = jnp.where(near_eq & ge, -affinity, zero)
    neg_arg = jnp.where(near_eq & (~ge), affinity, zero)
    cs_near = jnp.where(ge, exp_f * (-jnp.expm1(pos_arg)), exp_r * jnp.expm1(neg_arg))
    cs_raw = jnp.where(near_eq, cs_near, exp_f - exp_r)
    cs_fin = ok & ef_fin & er_fin & jnp.isfinite(cs_raw)
    cs_ovf = ok & (affinity != zero) & (~cs_fin)
    dnet_s = jnp.where(
        cs_ovf, sgn_a * _ovf_mul_jax(dscale), jnp.where(cs_fin, cs_raw, zero) * dscale
    )

    cf_raw = safe_s * exp_f
    cr_raw = -safe_s * exp_r
    cf_ok = ef_fin & jnp.isfinite(cf_raw)
    cr_ok = er_fin & jnp.isfinite(cr_raw)
    cf_ovf = ok & (safe_s != zero) & (~cf_ok)
    cr_ovf = ok & (safe_s != zero) & (~cr_ok)
    dnet_f_sep = jnp.where(
        cf_ovf, sgn_s * _ovf_mul_jax(dforward), jnp.where(cf_ok, cf_raw, zero) * dforward
    )
    dnet_r_sep = jnp.where(
        cr_ovf, -sgn_s * _ovf_mul_jax(dreverse), jnp.where(cr_ok, cr_raw, zero) * dreverse
    )

    d_max = jnp.where(ge, dforward, dreverse)
    c_net_raw = safe_s * cs_near
    c_min_raw = safe_s * jnp.where(ge, exp_r, exp_f)
    c_net_ok = near_eq & cs_fin & jnp.isfinite(c_net_raw) & cf_ok & cr_ok
    dnet_near = (
        jnp.where(c_net_ok, c_net_raw, zero) * d_max
        + jnp.where(c_net_ok, c_min_raw, zero) * daffinity
    )
    both_ovf = ok & (safe_s != zero) & (~cf_ok) & (~cr_ok)
    dnet_both_ovf = (
        jnp.where(affinity != zero, (sgn_s * sgn_a) * _ovf_mul_jax(d_max), zero)
        + sgn_s * _ovf_mul_jax(daffinity)
    )
    dnet_fr = jnp.where(
        c_net_ok,
        dnet_near,
        jnp.where(both_ovf, dnet_both_ovf, dnet_f_sep + dnet_r_sep),
    )

    dnet = dnet_fr + dnet_s
    return (net, affinity), (dnet, daffinity)


def _flux_from_logs(forward, reverse, scale_fmol_per_s, *, xp):
    if xp is jnp:
        dtype = jnp.result_type(forward, reverse, scale_fmol_per_s)
        if not jnp.issubdtype(dtype, jnp.floating):
            dtype = jnp.asarray(0.0).dtype
        f, r, s = jnp.broadcast_arrays(
            jnp.asarray(forward, dtype=dtype),
            jnp.asarray(reverse, dtype=dtype),
            jnp.asarray(scale_fmol_per_s, dtype=dtype),
        )
        return _flux_from_logs_jax(f, r, s)
    return _flux_from_logs_impl(forward, reverse, scale_fmol_per_s, xp=xp)


def reversible_flux(activity, reactants, products, delta_mu_RT, scale_fmol_per_s, *, xp=jnp):
    """Return net fmol/s and dimensionless affinity; activities must be positive.

    scale = volume * standard concentration * forward_rate_per_s. The reverse
    constant is forward_rate_per_s * exp(delta_mu_RT), enforcing detailed balance.
    The expm1 form retains small differences near equilibrium without clipping.
    Species and reactions occupy the final two axes.
    """
    logarithm = xp.log(activity)
    forward = xp.sum(xp.where(reactants != 0, reactants * logarithm, 0.0), axis=-2)
    reverse = xp.sum(xp.where(products != 0, products * logarithm, 0.0), axis=-2) + delta_mu_RT
    return _flux_from_logs(forward, reverse, scale_fmol_per_s, xp=xp)


def reversible_flux_entries(
    entry_log_a, entry_alpha, entry_beta, delta_mu_RT, scale_fmol_per_s, *, xp=jnp
):
    """Sparse per-entry peer of reversible_flux on route-major [..., R, M] arrays.

    entry_log_a, entry_alpha and entry_beta share shape [..., R, M] (M >= 1): each
    route's unique touched species in strictly ascending species row order, with
    zero coefficients and finite log activities in padded slots. Species sums fold
    along the entry axis via species_sum so host and device agree and small widths
    unroll automatically.
    """
    fwd_terms = xp.where(entry_alpha != 0, entry_alpha * entry_log_a, 0.0)
    rev_terms = xp.where(entry_beta != 0, entry_beta * entry_log_a, 0.0)
    forward = species_sum(xp.moveaxis(fwd_terms, -1, 0), xp=xp)
    reverse = species_sum(xp.moveaxis(rev_terms, -1, 0), xp=xp) + delta_mu_RT
    return _flux_from_logs(forward, reverse, scale_fmol_per_s, xp=xp)
