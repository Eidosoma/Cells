"""Reversible ideal mass action with rate ratios fixed by standard potentials."""

import jax.numpy as jnp

from cells.modules import species_sum


def _flux_from_logs(forward, reverse, scale_fmol_per_s, *, xp):
    affinity = forward - reverse
    net = (
        scale_fmol_per_s
        * xp.exp(xp.maximum(forward, reverse))
        * (-xp.expm1(-xp.abs(affinity)))
        * xp.sign(affinity)
    )
    return net, affinity


def reversible_flux(activity, reactants, products, delta_mu_RT, scale_fmol_per_s, *, xp=jnp):
    """Return net fmol/s and dimensionless affinity; activities must be positive.

    scale = volume * standard concentration * forward_rate_per_s. The reverse
    constant is forward_rate_per_s * exp(delta_mu_RT), enforcing detailed balance.
    The expm1 form retains small differences near equilibrium without clipping.
    Species and reactions occupy the final two axes.
    """
    logarithm = xp.log(activity)
    forward = xp.sum(reactants * logarithm, axis=-2)
    reverse = xp.sum(products * logarithm, axis=-2) + delta_mu_RT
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
    forward = species_sum(xp.moveaxis(entry_alpha * entry_log_a, -1, 0), xp=xp)
    reverse = species_sum(xp.moveaxis(entry_beta * entry_log_a, -1, 0), xp=xp) + delta_mu_RT
    return _flux_from_logs(forward, reverse, scale_fmol_per_s, xp=xp)
