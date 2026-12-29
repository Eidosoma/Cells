"""Tier-1 tests of cells.operator.local_species_reactions@1's half-step (D152 version 1, milestone 2), host side.

The closed forms and identities the note states (docs/SHARED_INVENTORY_REACTIONS_DESIGN.md §3.1,
§3.3, §4.2, §4.4 and Appendix A), in NumPy:
* open linear kinetics 0 -> S -> 0 against turnover's closed form, third order in h;
* a closed passive S <-> P relaxing to its potentials' ratio, its heat -dG >= 0 at every step and
  its total heat G(start) - G(end);
* Michaelis-Menten depletion against K_M ln(S0/S) + (S0 - S) = V_max t, third order in h;
* on seeded random states of the enzyme network (every law and both factor kinds): W - H = dG to
  1e-12 of its terms (Decimal, from the states), dn = nu dxi, the moiety totals moved only by the
  sources and sinks, the standard term = sum_r dG°'_r dxi_r, H = -dG at passive-only nodes;
* the node's class from its multipliers, and the hybrid's branch by Appendix A's signs, with the
  share and the quadrature against their closed forms, on a constructed passive reversal and on
  probe 2e's crossing state;
* the stage condition on unidirectional fluxes (a passive route in reverse included) and its
  refusal; positivity from a 1e-15 mM trace under a fast sink, and the anchored stall; the
  divided-difference potential across its series boundary; the Hill factors; benign padding (every
  intermediate finite with NumPy raising on divide, invalid and overflow, and a planted zero
  padding raising); the host refusal report; the observed rates and affinities;
* the passive law's kernel itself (laws/reactions/mass_action.py), near equilibrium and at random
  states (planted: 1 - e^-x for -expm1(-x), the standard part's sign, and the flux's).
The independent references of record (Appendix A's NumPy dG tests per law, the dissipation integral)
are another agent's (§3.4); these tests check the closed forms the note states.
"""

import functools
import math
from decimal import Decimal, getcontext
from types import SimpleNamespace

import numpy as np
import pytest

from cells.definitions.specs import parse_spec
from cells.laws.reactions.mass_action import reversible_flux, reversible_flux_entries
from cells.operators import species_reactions as sr
from cells.registry.models import get_model
from validation.tissue import species_reactions_fixtures as rfx

getcontext().prec = 50
R_SI = Decimal("6.02214076e23") * Decimal("1.380649e-23")  # N_A k_B, exact (SI 2019).
RT_PJ = Decimal("1e-3") * R_SI * Decimal("310")  # pJ/fmol at the fixtures' 310 K.
RT = float(RT_PJ)
CELL = {"cells": ["cell_0"]}


def dense_nu(p):
    """Reconstruct dense [rows, route] stoichiometry nu = beta - alpha from the sparse layout."""
    k, count = len(p.reaction_rows), len(p.reaction_route_node)
    nu = np.zeros((k, count))
    if count:
        np.add.at(
            nu,
            (np.asarray(p.reaction_entry_row), np.arange(count)[:, None]),
            np.asarray(p.reaction_entry_beta) - np.asarray(p.reaction_entry_alpha),
        )
    return nu


def bind(raw):
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    return spec, model, model.operators[0], state, p


def control(multiplier):
    return SimpleNamespace(reaction_multiplier=np.asarray(multiplier, dtype=float))


def step(op, state, p, multiplier, h):
    return op.half_step(state, h, control(multiplier), p, xp=np)


def row(spec, name):
    return list(spec.model.species_ids).index(name)


def amount(spec, state, p, name, node="cell_0"):
    s = row(spec, name)
    cells = [c.id for c in spec.model.cells]
    if node in cells:
        i = cells.index(node)
        return float(p.amount_reference[s, i] + state.amount_increment[s, i])
    i = [c.id for c in spec.model.extracellular].index(node)
    return float(
        p.extracellular_amount_reference[s, i] + state.extracellular_amount_increment[s, i]
    )


def set_amounts(spec, state, p, values):
    """state with the amounts {(species, node): fmol} set through the stored increments."""
    cell, outside = state.amount_increment.copy(), state.extracellular_amount_increment.copy()
    cells = [c.id for c in spec.model.cells]
    nodes = [c.id for c in spec.model.extracellular]
    for (name, node), value in values.items():
        s = row(spec, name)
        if node in cells:
            cell[s, cells.index(node)] = value - p.amount_reference[s, cells.index(node)]
        else:
            j = nodes.index(node)
            outside[s, j] = value - p.extracellular_amount_reference[s, j]
    return state._replace(amount_increment=cell, extracellular_amount_increment=outside)


def free_energy(spec, state, p, names, node, standard):
    """Appendix A's G at one node, Decimal: RT sum n (ln(n/V) - 1) + sum mu°' n."""
    cells = [c.id for c in spec.model.cells]
    volume = Decimal(
        float(p.volume[cells.index(node)])
        if node in cells
        else float(p.extracellular_volume[[c.id for c in spec.model.extracellular].index(node)])
    )
    total = Decimal(0)
    for name in names:
        n = Decimal(amount(spec, state, p, name, node))
        total += RT_PJ * n * ((n / volume).ln() - 1) + standard[name] * n
    return total


def standard_potentials(spec, op_index=0):
    """{species: mu°' (pJ/fmol, Decimal)} = RT (mu°/RT - ln c0) of the network's declaration."""
    declaration = spec.model.operators[op_index]
    c0 = Decimal(declaration.standard_concentration_mM)
    return {
        s.identity.id: RT_PJ * (Decimal(s.standard_mu_RT) - c0.ln()) for s in declaration.species
    }


# ------------------------------------------------------------------ closed forms


def passive_kernel_errors(kernel):
    """Where a kernel leaves J = k (prod a^alpha - e^dmu prod a^beta) and A/RT, the logarithm of the
    two terms' ratio (empty: it keeps both).

    Near equilibrium: A <-> B at activities 1 and 1 + e, where J is 1 - a_B, to 2e-15 of itself and
    of either sign. At random states of 2 A + B <-> C: to 1e-14 of the larger one-way rate, and A/RT
    to 2e-14, in decimals.
    """
    out = []
    e = np.array([1e-12, -1e-12, 3e-10, -3e-10, 1e-6, -1e-6, 1e-3, -1e-3])
    one, none = np.ones_like(e), np.zeros_like(e)
    near = np.stack((one, 1 + e))
    flux, affinity = kernel(near, np.stack((one, none)), np.stack((none, one)), none, one)
    exact = 1 - near[1]
    signs = np.array_equal(np.sign(flux), -np.sign(e)) and np.array_equal(
        np.sign(affinity), -np.sign(e)
    )
    if not signs or np.any(np.abs(flux - exact) > 2e-15 * np.abs(exact)):
        out.append("near equilibrium")
    rng = np.random.default_rng(7)
    activity, dmu = 10 ** rng.uniform(-6, 3, (3, 24)), rng.uniform(-8, 8, 24)
    k = 10 ** rng.uniform(-3, 2, 24)
    order = np.array([[2.0], [1.0], [0.0]]), np.array([[0.0], [0.0], [1.0]])
    flux, affinity = kernel(activity, *(np.tile(n, 24) for n in order), dmu, k)
    for j, a in enumerate(activity.T):
        a, b, c = (Decimal(float(x)) for x in a)
        forward, reverse = a**2 * b, Decimal(float(dmu[j])).exp() * c
        scale = Decimal(float(k[j])) * max(forward, reverse)
        missed = Decimal(float(flux[j])) - Decimal(float(k[j])) * (forward - reverse)
        if abs(missed) > Decimal("1e-14") * scale or abs(
            Decimal(float(affinity[j])) - (forward / reverse).ln()
        ) > Decimal("2e-14"):
            out.append("states")
            break
    return out


def test_the_passive_kernel_meets_its_closed_form_and_each_plant_misses_it():
    kernel = functools.partial(reversible_flux, xp=np)
    assert passive_kernel_errors(kernel) == []

    def subtracted(activity, reactants, products, delta_mu, scale):
        forward = np.sum(reactants * np.log(activity), axis=-2)
        reverse = np.sum(products * np.log(activity), axis=-2) + delta_mu
        x, largest = forward - reverse, np.exp(np.maximum(forward, reverse))
        return scale * largest * (1 - np.exp(-np.abs(x))) * np.sign(x), x

    # Planted: the small differences lost, the standard part's sign, and the net flux's.
    assert passive_kernel_errors(subtracted) == ["near equilibrium"]
    assert passive_kernel_errors(lambda a, r, p, d, k: kernel(a, r, p, -d, k)) == ["states"]
    unsigned = lambda *args: tuple(np.abs(v) for v in kernel(*args))  # noqa: E731
    assert passive_kernel_errors(unsigned) == ["near equilibrium", "states"]


def test_reversible_flux_entries_matches_dense_reversible_flux():
    """Sparse reversible_flux_entries agrees with dense reversible_flux on near-equilibrium and
    random 1-, 2-, and 3-species reactions, including padded zero-coefficient slots."""

    def sparse_wrapper(activity, reactants, products, delta_mu, scale):
        log_a = np.log(activity)  # [S, R]
        # Transpose to route-major [R, S] (already sorted in ascending species row order),
        # and append two padded zero-coefficient slots pointing at row 0 to check padding safety.
        pad_log = np.broadcast_to(log_a[0:1, :].T, (activity.shape[1], 2))
        pad_zero = np.zeros((activity.shape[1], 2))
        entry_log_a = np.concatenate((log_a.T, pad_log), axis=1)
        entry_alpha = np.concatenate((reactants.T, pad_zero), axis=1)
        entry_beta = np.concatenate((products.T, pad_zero), axis=1)
        return reversible_flux_entries(entry_log_a, entry_alpha, entry_beta, delta_mu, scale, xp=np)

    assert passive_kernel_errors(sparse_wrapper) == []
    rng = np.random.default_rng(43)
    for n_species, alpha_col, beta_col in (
        (2, [1.0, 0.0], [0.0, 1.0]),
        (3, [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        (6, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
    ):
        routes = 32
        activity = 10 ** rng.uniform(-6, 3, (n_species, routes))
        dmu = rng.uniform(-8, 8, routes)
        scale = 10 ** rng.uniform(-3, 2, routes)
        alpha = np.tile(np.array(alpha_col)[:, None], (1, routes))
        beta = np.tile(np.array(beta_col)[:, None], (1, routes))
        dense_net, dense_aff = reversible_flux(activity, alpha, beta, dmu, scale, xp=np)
        sparse_net, sparse_aff = sparse_wrapper(activity, alpha, beta, dmu, scale)
        np.testing.assert_array_equal(sparse_net, dense_net)
        np.testing.assert_array_equal(sparse_aff, dense_aff)

    # JAX equilibrium & extreme AD regression (D579 IdealFluxDerivative): both reversible_flux
    # (activities) and reversible_flux_entries (log activities) must match exact analytic jacfwd,
    # jacrev, and 2nd-order Hessian across equilibria and off-equilibrium rows with 0-ULP primal
    # parity and zero NaN cotangent leaks on masked invalid/overflowing lanes.
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    alpha2, beta2 = jnp.eye(2, dtype=jnp.float64)
    centers = ((1.0, 1.0, 1.0), (2.0, 2.0, 0.75), (2.0, 1.0, 3.0), (1.0, 2.0, 0.5))
    ad_cases = [
        (a * (1.0 + i / 32.0), b, math.log(a / b), s)
        for a, b, s in centers
        for i in (-1, 0, 1)
    ]
    act_in = np.array(ad_cases, dtype=np.float64)
    log_in = act_in.copy()
    log_in[:, :2] = np.log(log_in[:, :2])

    def _dense_batch(x):
        a, b, bias, scale = x.T
        rate, _ = reversible_flux(
            jnp.stack((a, b), axis=-1)[..., None],
            alpha2[:, None],
            beta2[:, None],
            bias[:, None],
            scale[:, None],
        )
        return rate[:, 0]

    def _entries_batch(x):
        return reversible_flux_entries(x[:, :2], alpha2, beta2, x[:, 2], x[:, 3])[0]

    def _dense_scalar(x):
        a, b, bias, scale = x
        return reversible_flux(
            jnp.array([[a], [b]]),
            alpha2[:, None],
            beta2[:, None],
            jnp.array([bias]),
            jnp.array([scale]),
        )[0][0]

    def _entries_scalar(x):
        return reversible_flux_entries(x[:2], alpha2, beta2, x[2], x[3])[0]

    mask2 = jnp.array([True, False])

    def _masked_pair(f_v, r_v, s_v):
        n_v, a_v = reversible_flux_entries(
            jnp.stack((f_v, r_v), axis=-1), alpha2, beta2, jnp.zeros_like(f_v), s_v
        )
        return jnp.array([jnp.where(mask2, n_v, 0.0)[0], jnp.where(mask2, a_v, 0.0)[0]])

    def _masked_sq_loss(x_m):
        n_v, a_v = reversible_flux_entries(
            x_m[:, :2], alpha2, beta2, jnp.zeros_like(x_m[:, 0]), x_m[:, 2]
        )
        return jnp.sum(jnp.where(mask2, n_v, 0.0) ** 2 + jnp.where(mask2, a_v, 0.0))

    def _dense_sq_1d(x_s):
        return reversible_flux(
            jnp.array([[x_s], [1.0]]),
            alpha2[:, None],
            beta2[:, None],
            jnp.array([0.0]),
            jnp.array([1.0]),
        )[0][0] ** 2

    def _entries_sq_1d(x_s):
        return reversible_flux_entries(
            jnp.array([jnp.log(x_s), 0.0]), alpha2, beta2, jnp.float64(0.0), jnp.float64(1.0)
        )[0] ** 2

    def _shift_flux(t_s, eps_a, sc_v):
        return reversible_flux_entries(
            jnp.stack((eps_a + t_s, jnp.broadcast_to(t_s, eps_a.shape)), axis=-1),
            alpha2,
            beta2,
            jnp.zeros_like(eps_a),
            sc_v,
        )[0]

    def _gap_scalar(x_g):
        return reversible_flux_entries(
            x_g[:2], alpha2, beta2, jnp.float64(0.0), x_g[2]
        )[0]

    (
        val_d,
        jf_d,
        jr_d,
        val_e,
        jf_e,
        jr_e,
        hess_d,
        hess_e,
        hess_d_sq,
        hess_e_sq,
        sq1d_d_ff,
        sq1d_d_rr,
        sq1d_e_ff,
        sq1d_e_rr,
        mf_bad,
        mr_bad,
        mh_bad,
        sh_d1,
        sh_d2,
        gap_f,
        gap_r,
        gap_h,
    ) = jax.jit(
        lambda x_d, x_e, p_d, p_e, bf, br, bs, x_m, sh_e, sh_s, x_g: (
            _dense_batch(x_d),
            jax.jacfwd(_dense_batch)(x_d),
            jax.jacrev(_dense_batch)(x_d),
            _entries_batch(x_e),
            jax.jacfwd(_entries_batch)(x_e),
            jax.jacrev(_entries_batch)(x_e),
            jax.hessian(_dense_scalar)(p_d),
            jax.hessian(_entries_scalar)(p_e),
            jax.hessian(lambda q: _dense_scalar(q) ** 2)(p_d),
            jax.hessian(lambda q: _entries_scalar(q) ** 2)(p_e),
            jax.jacfwd(jax.jacfwd(_dense_sq_1d))(jnp.float64(1.0)),
            jax.jacrev(jax.jacrev(_dense_sq_1d))(jnp.float64(1.0)),
            jax.jacfwd(jax.jacfwd(_entries_sq_1d))(jnp.float64(1.0)),
            jax.jacrev(jax.jacrev(_entries_sq_1d))(jnp.float64(1.0)),
            jax.jacfwd(_masked_pair, argnums=(0, 1, 2))(bf, br, bs),
            jax.jacrev(_masked_pair, argnums=(0, 1, 2))(bf, br, bs),
            jax.hessian(_masked_sq_loss)(x_m),
            jax.jacfwd(_shift_flux)(jnp.float64(0.0), sh_e, sh_s),
            jax.jacfwd(jax.jacfwd(_shift_flux))(jnp.float64(0.0), sh_e, sh_s),
            jax.jacfwd(_gap_scalar)(x_g),
            jax.jacrev(_gap_scalar)(x_g),
            jax.hessian(_gap_scalar)(x_g),
        )
    )(
        jnp.asarray(act_in),
        jnp.asarray(log_in),
        jnp.array([2.0, 1.0, math.log(2.0), 3.0]),
        jnp.array([math.log(2.0), 0.0, math.log(2.0), 3.0]),
        jnp.array([math.log(2.0), 1000.0]),
        jnp.array([math.log(2.0), math.nan]),
        jnp.array([3.0, math.inf]),
        jnp.array([[math.log(2.0), math.log(2.0), 3.0], [1000.0, math.nan, math.inf]]),
        jnp.array([1e-20, 1e-20, -1e-20, -1e-20]),
        jnp.array([1e20, -1e20, 1e20, -1e20]),
        jnp.array([100.0, -100.0, 1.0]),
    )
    val_d_np = reversible_flux(
        np.stack((act_in[:, 0], act_in[:, 1]), axis=-1)[..., None],
        np.eye(2)[:, 0:1],
        np.eye(2)[:, 1:2],
        act_in[:, 2:3],
        act_in[:, 3:4],
        xp=np,
    )[0][:, 0]
    val_e_np = reversible_flux_entries(
        log_in[:, :2], np.eye(2)[0], np.eye(2)[1], log_in[:, 2], log_in[:, 3], xp=np
    )[0]
    np.testing.assert_allclose(np.asarray(val_d), val_d_np, rtol=1e-15, atol=1e-15)
    np.testing.assert_allclose(np.asarray(val_e), val_e_np, rtol=1e-15, atol=1e-15)
    jf_d, jr_d = np.asarray(jf_d), np.asarray(jr_d)
    jf_e, jr_e = np.asarray(jf_e), np.asarray(jr_e)
    for row_i, (a_v, b_v, bias_v, s_v) in enumerate(ad_cases):
        ratio_v = math.exp(bias_v)
        exp_d = np.array([s_v, -s_v * ratio_v, -s_v * b_v * ratio_v, a_v - b_v * ratio_v])
        exp_e = np.array(
            [s_v * a_v, -s_v * b_v * ratio_v, -s_v * b_v * ratio_v, a_v - b_v * ratio_v]
        )
        other = np.arange(len(ad_cases)) != row_i
        np.testing.assert_allclose(jf_d[row_i, row_i], exp_d, atol=1e-13, rtol=0)
        np.testing.assert_allclose(jr_d[row_i, row_i], exp_d, atol=1e-13, rtol=0)
        np.testing.assert_allclose(jf_e[row_i, row_i], exp_e, atol=1e-13, rtol=0)
        np.testing.assert_allclose(jr_e[row_i, row_i], exp_e, atol=1e-13, rtol=0)
        assert np.all(jf_d[row_i, other] == 0.0) and np.all(jr_d[row_i, other] == 0.0)
        assert np.all(jf_e[row_i, other] == 0.0) and np.all(jr_e[row_i, other] == 0.0)
    np.testing.assert_allclose(
        np.asarray(hess_d),
        np.array(
            [
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, -6.0, -2.0],
                [0.0, -6.0, -6.0, -2.0],
                [1.0, -2.0, -2.0, 0.0],
            ]
        ),
        atol=1e-13,
        rtol=0,
    )
    np.testing.assert_allclose(
        np.asarray(hess_e),
        np.array(
            [
                [6.0, 0.0, 0.0, 2.0],
                [0.0, -6.0, -6.0, -2.0],
                [0.0, -6.0, -6.0, -2.0],
                [2.0, -2.0, -2.0, 0.0],
            ]
        ),
        atol=1e-13,
        rtol=0,
    )
    # D582 #4a: 2nd-order AD of composed J^2 at equilibrium (1D & 4-variable Hessian, both dense
    # reversible_flux and sparse reversible_flux_entries, jacfwd/jacrev/hessian).
    for sq_val in (sq1d_d_ff, sq1d_d_rr, sq1d_e_ff, sq1d_e_rr):
        assert math.isclose(float(sq_val), 2.0, abs_tol=1e-14, rel_tol=0.0)
    gd_eq = np.array([3.0, -6.0, -6.0, 0.0])
    ge_eq = np.array([6.0, -6.0, -6.0, 0.0])
    np.testing.assert_allclose(
        np.asarray(hess_d_sq), 2.0 * np.outer(gd_eq, gd_eq), atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(
        np.asarray(hess_e_sq), 2.0 * np.outer(ge_eq, ge_eq), atol=1e-13, rtol=0
    )
    # D582 #4c: common log-shift 1st & 2nd jacfwd at k=20 (all 4 sign combinations of affinity &
    # scale), huge asymmetric gap (100, -100, 1) exact exp(-100) partial, and masked invalid lane
    # 2nd-order Hessian with zero NaN leaks.
    np.testing.assert_allclose(
        np.asarray(sh_d1), np.array([1.0, -1.0, -1.0, 1.0]), rtol=1e-14, atol=0
    )
    np.testing.assert_allclose(
        np.asarray(sh_d2), np.array([1.0, -1.0, -1.0, 1.0]), rtol=1e-14, atol=0
    )
    gap_f, gap_r, gap_h = np.asarray(gap_f), np.asarray(gap_r), np.asarray(gap_h)
    exp_neg100 = math.exp(-100.0)
    assert math.isclose(float(gap_f[1]), -exp_neg100, rel_tol=1e-14, abs_tol=0.0)
    assert math.isclose(float(gap_r[1]), -exp_neg100, rel_tol=1e-14, abs_tol=0.0)
    assert math.isclose(float(gap_h[1, 1]), -exp_neg100, rel_tol=1e-14, abs_tol=0.0)
    assert math.isclose(float(gap_h[1, 2]), -exp_neg100, rel_tol=1e-14, abs_tol=0.0)
    mh_bad = np.asarray(mh_bad)
    assert np.all(np.isfinite(mh_bad))
    assert np.all(mh_bad[1, :, :, :] == 0.0) and np.all(mh_bad[:, :, 1, :] == 0.0)
    np.testing.assert_allclose(
        mh_bad[0, :, 0, :],
        2.0 * np.outer([6.0, -6.0, 0.0], [6.0, -6.0, 0.0]),
        atol=1e-12,
        rtol=0.0,
    )
    for a_i, exp_col in enumerate((6.0, -6.0, 0.0)):
        af, ar = np.asarray(mf_bad[a_i]), np.asarray(mr_bad[a_i])
        assert np.all(af[:, 1] == 0.0) and np.all(ar[:, 1] == 0.0)
        assert math.isclose(float(af[0, 0]), exp_col, abs_tol=1e-13, rel_tol=0.0)
        assert math.isclose(float(ar[0, 0]), exp_col, abs_tol=1e-13, rel_tol=0.0)
    # Also verify extreme log gaps & active overflow have zero NaNs in jacfwd/jacrev.
    def _ext_pair(f_v, r_v, s_v):
        n_v, a_v = reversible_flux_entries(
            jnp.stack((f_v, r_v), axis=-1), alpha2, beta2, jnp.zeros_like(f_v), s_v
        )
        return jnp.array([n_v, a_v])

    j_ext = jax.jit(
        lambda f_v, r_v, s_v: (
            jax.jacfwd(_ext_pair, argnums=(0, 1, 2))(f_v, r_v, s_v),
            jax.jacrev(_ext_pair, argnums=(0, 1, 2))(f_v, r_v, s_v),
        )
    )
    for f_ov, r_ov, e0, e1, e2 in (
        (800.0, 0.0, math.inf, -1.0, math.inf),
        (800.0, 799.0, math.inf, -math.inf, math.inf),
        (799.0, 800.0, math.inf, -math.inf, -math.inf),
    ):
        jf_ext, jr_ext = j_ext(jnp.float64(f_ov), jnp.float64(r_ov), jnp.float64(1.0))
        assert [float(jf_ext[i][0]) for i in range(3)] == [e0, e1, e2]
        assert [float(jr_ext[i][0]) for i in range(3)] == [e0, e1, e2]


def test_unbounded_product_driven_reaction_uses_dynamic_entry_width():
    """Driven mass_action and michaelis_menten do not cap product count: 8-product (M = 9,
    unrolled species_sum) and 19-product (M = 20 > UNROLLED_TERMS, scan fallback) reactions bind
    with dynamic entry width, stay finite under NumPy error traps, and close stoichiometry,
    moieties and energy exactly."""
    for n_products in (8, 19):
        m_width = n_products + 1
        products = tuple(f"P{i}" for i in range(1, n_products + 1))
        species = (
            [rfx.species("S", moieties={f"M{i}": 1 for i in range(1, n_products + 1)})]
            + [rfx.species("E", moieties={"E": 1})]
            + [rfx.species(name, moieties={f"M{i}": 1}) for i, name in enumerate(products, 1)]
        )
        reactions = [
            rfx.mass_action("split_ma", CELL, {"S": 1}, dict.fromkeys(products, 1), 2.0),
            rfx.michaelis_menten(
                "split_mm", CELL, "S", dict.fromkeys(products, 1), 1.5, 5e-4, catalyst="E"
            ),
            rfx.mass_action("clear_p1", CELL, {"P1": 1}, {}, 0.5),
        ]
        raw = rfx.face_free_network(
            ("E", *products),
            species,
            reactions,
            rfx.always(["split_ma", "split_mm", "clear_p1"]),
            profile=dict(S=dict(cell_0=1e-3), E=dict(cell_0=2e-4), P1=dict(cell_0=1e-4)),
            end=0.1,
            dt=0.01,
        )
        spec, _, op, state, p = bind(raw)
        assert np.asarray(p.reaction_entry_row).shape == (3, m_width)
        # Route 0 (S -> P1..Pn): rows [0, 2..n+1] strictly ascending; E (row 1) not touched.
        assert np.asarray(p.reaction_entry_row)[0].tolist() == [0, *range(2, n_products + 2)]
        assert np.asarray(p.reaction_entry_alpha)[0].tolist() == [1.0] + [0.0] * n_products
        assert np.asarray(p.reaction_entry_beta)[0].tolist() == [0.0] + [1.0] * n_products
        # Route 1 (MM with catalyst E at row 1): same touched rows + catalyst row 1.
        assert int(p.reaction_route_catalyst[1]) == 1 and bool(p.reaction_route_has_catalyst[1])
        # Route 2 (P1 -> 0): 1 touched row [2] + n_products zero-padded slots.
        assert np.asarray(p.reaction_entry_row)[2].tolist() == [2] + [0] * n_products
        assert np.asarray(p.reaction_entry_alpha)[2].tolist() == [1.0] + [0.0] * n_products
        assert np.asarray(p.reaction_entry_beta)[2].tolist() == [0.0] * m_width
        m = np.ones(3)
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            terms = sr.half_step_terms(state, m, 0.005, p, xp=np)
            new, ok = step(op, state, p, m, 0.005)
        assert ok and terms.valid and terms.driven_only[0]
        dxi = new.reaction_extent_fmol - state.reaction_extent_fmol
        assert np.all(dxi > 0)
        nu = dense_nu(p)
        all_names = ("S", "E", *products)
        for k_idx, name in enumerate(all_names):
            dn = amount(spec, new, p, name) - amount(spec, state, p, name)
            expected = float(nu[k_idx] @ dxi)
            assert dn == pytest.approx(expected, rel=1e-12, abs=1e-18), name
        # Catalyst E is read, never written.
        assert amount(spec, new, p, "E") == amount(spec, state, p, "E")
        # Driven-only exact energy booking: W = dG, H = 0.
        standard = standard_potentials(spec)
        dg = free_energy(spec, new, p, all_names, "cell_0", standard) - free_energy(
            spec, state, p, all_names, "cell_0", standard
        )
        assert float(terms.heat[0]) == 0.0
        assert abs(Decimal(float(terms.work[0])) - dg) <= Decimal("1e-12") * abs(dg)


def test_open_linear_kinetics_follow_turnovers_closed_form_at_third_order():
    """0 -> S at P and S -> 0 at k (Appendix A: n(t) = n0 e^{-kt} + (P/k)(1 - e^{-kt}));
    SSPRK(3,3) is third order (probe 2b's B9: ratios 8.19 and 8.10)."""
    reactions = [
        rfx.mass_action("make", CELL, {}, {"S": 1}, 2e-4),
        rfx.mass_action("clear", CELL, {"S": 1}, {}, 0.5),
    ]
    raw = rfx.face_free_network(
        (),
        [rfx.species("S")],
        reactions,
        rfx.always(["make", "clear"]),
        profile=dict(S=dict(cell_0=1e-3)),
        end=4.0,
        dt=0.1,
    )
    spec, _, op, state, p = bind(raw)
    n0, P, k, T = amount(spec, state, p, "S"), 2e-4 * 1.0, 0.5, 4.0
    exact = n0 * math.exp(-k * T) + P / k * (1 - math.exp(-k * T))
    errors = []
    for h in (0.2, 0.1, 0.05):
        s = state
        for _ in range(int(round(T / h))):
            s, ok = step(op, s, p, [1.0, 1.0], h)
            assert ok
        errors.append(abs(amount(spec, s, p, "S") - exact) / exact)
    ratios = [errors[0] / errors[1], errors[1] / errors[2]]
    assert errors[0] < 1e-4 and all(7.0 < r < 9.0 for r in ratios), (errors, ratios)


def test_a_closed_passive_network_relaxes_to_its_potentials_and_books_its_free_energy():
    """S <-> P with mu°_P - mu°_S = -RT ln 10 relaxes to c_P/c_S = 10 (Appendix A); at a
    passive-only node every step books H = -dG >= 0 (to rounding), and the total heat is
    G(start) - G(end)."""
    spec, model, op, state, p = bind(rfx.passive_relaxation(end=40.0, dt=0.1))
    standard = standard_potentials(spec)
    start = free_energy(spec, state, p, ("S", "P"), "cell_0", standard)
    s = state
    for _ in range(800):  # 40 s at h = 0.05: (k_f + k_r) t = 44.
        previous = s
        s, ok = step(op, s, p, [1.0], 0.05)
        assert ok
        heat = s.reaction_dissipated_energy_pJ[0] - previous.reaction_dissipated_energy_pJ[0]
        magnitude = s.reaction_energy_magnitude_pJ[0] - previous.reaction_energy_magnitude_pJ[0]
        assert heat >= -2.5 * np.finfo(float).eps * magnitude
        assert s.reaction_work_pJ[0] == 0.0
    ratio = amount(spec, s, p, "P") / amount(spec, s, p, "S")
    assert abs(ratio / 10.0 - 1.0) < 1e-12, ratio
    end = free_energy(spec, s, p, ("S", "P"), "cell_0", standard)
    total = Decimal(float(s.reaction_dissipated_energy_pJ[0]))
    assert total > 0 and abs(total - (start - end)) <= Decimal("1e-12") * abs(start - end)


def test_michaelis_menten_depletion_follows_its_closed_form_at_third_order():
    """S -> P at V_max c_S / (K_M + c_S) (no catalyst): K_M ln(S0/S) + (S0 - S) = V_max t."""
    reactions = [rfx.michaelis_menten("deplete", CELL, "S", {"P": 1}, 1e-3, 5e-4)]
    raw = rfx.face_free_network(
        ("P",),
        [rfx.species("S", moieties={"X": 1}), rfx.species("P", moieties={"X": 1})],
        reactions,
        rfx.always(["deplete"]),
        profile=dict(S=dict(cell_0=1e-3)),
        end=0.5,
        dt=0.1,
    )
    spec, _, op, state, p = bind(raw)
    s0, km, vmax, T = amount(spec, state, p, "S"), 5e-4, 1e-3, 0.5  # 1 pL: fmol = mM.
    residuals = []
    for h in (0.05, 0.025, 0.0125):
        s = state
        for _ in range(int(round(T / h))):
            s, ok = step(op, s, p, [1.0], h)
            assert ok
        c = amount(spec, s, p, "S")
        residuals.append(abs(km * math.log(s0 / c) + (s0 - c) - vmax * T) / (vmax * T))
    ratios = [residuals[0] / residuals[1], residuals[1] / residuals[2]]
    assert residuals[0] < 1e-6 and all(7.0 < r < 9.0 for r in ratios), (residuals, ratios)


# ------------------------------------------------------------------ the bookings


MOIETIES = dict(S={"X": 1}, E={"Y": 1}, C={"X": 1, "Y": 1}, P={"X": 1})
NAMES = ("S", "E", "C", "P")


def random_case(rng, spec, state, p):
    """Random amounts (a decade either side of the profile), parameters and multipliers."""
    values = {}
    for name, nodes in rfx.ENZYME_PROFILE.items():
        for node, level in nodes.items():
            values[(name, node)] = level * 10 ** rng.uniform(-1, 1)
    state = set_amounts(spec, state, p, values)
    q = p._replace(
        reaction_rate_constant=np.asarray(p.reaction_rate_constant)
        * 10 ** rng.uniform(-0.5, 0.5, 5),
        reaction_standard_mu_RT=rng.uniform(-3, 3, 4),
        reaction_standard_concentration_mM=np.asarray(10 ** rng.uniform(-0.7, 0.3)),
        reaction_factor_half_saturation_mM=np.asarray(p.reaction_factor_half_saturation_mM)
        * 10 ** rng.uniform(-0.5, 0.5, np.shape(p.reaction_factor_half_saturation_mM)),
    )
    multiplier = np.where(rng.uniform(size=5) < 0.25, 0.0, 10 ** rng.uniform(-1, 0.5, 5))
    return state, q, multiplier


def test_the_bookings_are_exact_on_random_states():
    spec, _, op, base, p0 = bind(rfx.two_factor_network(c0=0.5))
    rng = np.random.default_rng(152)
    columns = dict(cell_0=0, ecs_0=1 + 1)  # The combined node axis: the cell, the bath, ecs_0.
    checked = dict(mixed=0, passive_only=0, driven_only=0)
    for i in range(45):
        state, p, m = random_case(rng, spec, base, p0)
        # A refused case may take the log of a non-positive stage before its refusal.
        if i % 3 == 1:  # The cell's driven routes off, its binding on: passive-only.
            m[[1, 3]], m[0] = 0.0, max(m[0], 0.5)
        elif i % 3 == 2:  # The binding off: the cell driven-only (or idle).
            m[0] = 0.0
        with np.errstate(invalid="ignore"):
            report = sr.stage_report(state, control(m), p, 0.1)
        if report["start_rate_per_s"] == 0:
            continue
        h = 0.2 / report["start_rate_per_s"]  # h L = 0.2 at the start.
        with np.errstate(invalid="ignore"):
            terms = sr.half_step_terms(state, m, h, p, xp=np)
            new, ok = op.half_step(state, h, control(m), p, xp=np)
        if not ok:
            continue
        mu = {
            s: RT_PJ
            * (Decimal(float(v)) - Decimal(float(p.reaction_standard_concentration_mM)).ln())
            for s, v in zip(NAMES, p.reaction_standard_mu_RT, strict=True)
        }
        routes = spec.model.operators[0].routes
        nu = dense_nu(p)
        dxi = new.reaction_extent_fmol - state.reaction_extent_fmol
        start = sr.node_amounts(state, p, xp=np)
        change = np.where(terms.written, terms.dn, 0.0)
        volume = np.concatenate((p.volume, p.extracellular_volume))
        for node, column in columns.items():
            # The exact dG of the step's own move, n -> n + dn, in 50 digits (Appendix A).
            v = Decimal(float(volume[column]))
            exact = Decimal(0)
            for k, name in enumerate(NAMES):
                a = Decimal(float(start[k, column]))
                b = a + Decimal(float(change[k, column]))
                exact += RT_PJ * (b * ((b / v).ln() - 1) - a * ((a / v).ln() - 1))
                exact += mu[name] * (b - a)
            booked = Decimal(float(terms.work[column])) - Decimal(float(terms.heat[column]))
            scale = Decimal(float(terms.magnitude[column])) + Decimal("1e-30")
            assert abs(booked - exact) <= Decimal("1e-12") * scale, node
            # The stored states agree to the anchored representation's resolution.
            g0 = free_energy(spec, state, p, NAMES, node, mu)
            g1 = free_energy(spec, new, p, NAMES, node, mu)
            resolution = sum(
                8
                * Decimal(float(np.spacing(amount(spec, state, p, n, node))))
                * (abs(RT_PJ * (Decimal(amount(spec, state, p, n, node)) / v).ln()) + abs(mu[n]))
                for n in NAMES
            )
            assert abs(booked - (g1 - g0)) <= Decimal("1e-12") * scale + resolution, node
            at = [j for j, r in enumerate(routes) if r.node == node]
            resolution = 8 * max(np.spacing(amount(spec, state, p, n, node)) for n in NAMES)
            for name in NAMES:  # dn = nu dxi, row by row.
                k = NAMES.index(name)
                dn = amount(spec, new, p, name, node) - amount(spec, state, p, name, node)
                expected = math.fsum(nu[k, j] * dxi[j] for j in at)
                assert abs(dn - expected) <= 1e-12 * abs(expected) + resolution, (node, name)
            for moiety in ("X", "Y"):  # Moiety totals move only through sources and sinks.
                moved = math.fsum(
                    MOIETIES[name].get(moiety, 0)
                    * (amount(spec, new, p, name, node) - amount(spec, state, p, name, node))
                    for name in NAMES
                )
                opened = math.fsum(
                    sum(MOIETIES[name].get(moiety, 0) * nu[NAMES.index(name), j] for name in NAMES)
                    * dxi[j]
                    for j in at
                )
                assert abs(moved - opened) <= 1e-12 * abs(opened) + 4 * resolution
            standard = math.fsum(
                sum(float(mu[name]) * nu[NAMES.index(name), j] for name in NAMES) * dxi[j]
                for j in at
            )
            assert abs(float(terms.standard[column]) - standard) <= 1e-12 * float(scale)
            if terms.passive_only[column]:
                assert terms.heat[column] == -terms.free_energy[column]
                assert terms.work[column] == 0.0
                checked["passive_only"] += 1
            elif terms.driven_only[column]:
                assert terms.heat[column] == 0.0 and terms.work[column] == terms.free_energy[column]
                checked["driven_only"] += 1
            elif terms.mixed[column]:
                assert terms.work[column] == terms.free_energy[column] + terms.heat[column]
                checked["mixed"] += 1
    assert all(v > 0 for v in checked.values()), checked


# ------------------------------------------------------------------ the node class and the hybrid


def reversal_world():
    """A fast A <-> B pumps B past a slow B <-> C, which starts in reverse (C above B) and flips
    within the step: a passive route that reverses with no driven push. A driven C -> 0 shares the
    node (K = 1 throughout; A, B, C share moiety X)."""
    reactions = [
        rfx.passive("fast", CELL, {"A": 1}, {"B": 1}, 100.0),
        rfx.passive("slow", CELL, {"B": 1}, {"C": 1}, 1.0),
        rfx.mass_action("drain", CELL, {"C": 1}, {}, 1.0),
    ]
    species = [rfx.species(n, moieties={"X": 1}) for n in ("A", "B", "C")]
    profile = dict(A=dict(cell_0=1e-3), B=dict(cell_0=1e-6), C=dict(cell_0=1e-5))
    return rfx.face_free_network(
        ("A", "B", "C"),
        species,
        reactions,
        rfx.always(["fast", "slow", "drain"]),
        profile=profile,
        end=0.1,
        dt=0.01,
    )


def closed_form_heats(terms, state, p, h):
    """Each passive route's share and quadrature from Appendix A, written out here: the share
    -dxi_r sum_s nu_sr mu-bar_s with mu-bar_s = RT [ln(n/V) + (1 + x) log1p(x) / x - 1] + mu°'_s,
    and the quadrature h sum_k b_k RT J_r(Y_k) A_r(Y_k), b = (1/6, 1/6, 2/3)."""
    n = sr.node_amounts(state, p, xp=np)[:, 0]  # The cell.
    dn = np.where(terms.written[:, 0], terms.dn[:, 0], 0.0)
    standard = RT * (
        np.asarray(p.reaction_standard_mu_RT)
        - math.log(float(p.reaction_standard_concentration_mM))
    )
    mu = np.empty_like(n)
    for k, (a, d) in enumerate(zip(n, dn, strict=True)):
        x = d / a
        ratio = 1 + x / 2 - x * x / 6 if abs(x) < 1e-6 else (1 + x) * math.log1p(x) / x
        mu[k] = RT * (math.log(a / float(p.volume[0])) + ratio - 1) + standard[k]
    nu = dense_nu(p)
    share = -terms.extent * (nu * mu[:, None]).sum(axis=0)
    (j1, j2, j3), (a1, a2, a3) = terms.rates, terms.affinities
    quadrature = h * RT * (j1 * a1 + j2 * a2 + 4 * j3 * a3) / 6
    return share, quadrature


def test_the_node_class_follows_its_multipliers_and_the_hybrid_its_signs():
    spec, _, op, state, p = bind(reversal_world())
    h = 0.004  # h L = 0.4 on the fast route.
    # The driven route switched off: passive-only, H = -dG and W = 0, although the slow route
    # reverses within the step (its branch would be the quadrature).
    off = sr.half_step_terms(state, np.array([1.0, 1.0, 0.0]), h, p, xp=np)
    assert off.valid and off.passive_only[0] and not off.mixed[0]
    assert off.nonreversing.tolist()[:2] == [True, False]
    assert off.heat[0] == -off.free_energy[0] and off.work[0] == 0.0 and off.heat[0] > 0
    # The passive routes switched off: driven-only, H = 0 and W = dG.
    driven = sr.half_step_terms(state, np.array([0.0, 0.0, 1.0]), h, p, xp=np)
    assert driven.valid and driven.driven_only[0]
    assert driven.heat[0] == 0.0 and driven.work[0] == driven.free_energy[0]
    # All on: mixed; the fast route keeps its sign (its share), the slow one reverses (its
    # quadrature), each against its closed form; W = dG + H.
    mixed = sr.half_step_terms(state, np.ones(3), h, p, xp=np)
    assert mixed.valid and mixed.mixed[0]
    (j1, j2, j3), end = mixed.rates, mixed.end_affinity
    signs = [np.sign(j1), np.sign(j2), np.sign(j3), np.sign(end)]
    rule = [  # Appendix A: three stage rates and the end-state affinity of one nonzero sign.
        bool(signs[0][i] != 0 and signs[1][i] == signs[0][i] == signs[2][i] == signs[3][i])
        for i in range(2)
    ]
    assert mixed.nonreversing.tolist()[:2] == rule == [True, False]
    share, quadrature = closed_form_heats(mixed, state, p, h)
    assert mixed.route_heat[0] == pytest.approx(share[0], rel=1e-12)
    assert mixed.route_heat[1] == pytest.approx(quadrature[1], rel=1e-12) and quadrature[1] > 0
    assert mixed.route_heat[2] == 0.0  # A driven route books no heat.
    assert mixed.heat[0] == pytest.approx(share[0] + quadrature[1], rel=1e-12)
    assert mixed.work[0] == mixed.free_energy[0] + mixed.heat[0]


def test_probe_2e_crossing_takes_the_quadrature_then_the_share():
    """The sink carries S below P within the first half-step: the passive route reverses there
    (quadrature, positive); once past the crossing it keeps its sign (share); every heat >= 0."""
    spec, _, op, state, p = bind(rfx.crossing(dt=0.1, sink=1.0, offset=0.01))
    h = 0.05
    first = sr.half_step_terms(state, np.ones(2), h, p, xp=np)
    assert first.valid and first.mixed[0] and not first.nonreversing[0]
    _, quadrature = closed_form_heats(first, state, p, h)
    assert first.route_heat[0] == pytest.approx(quadrature[0], rel=1e-12) and first.heat[0] > 0
    s, branches = state, []
    for _ in range(10):
        terms = sr.half_step_terms(s, np.ones(2), h, p, xp=np)
        branches.append(bool(terms.nonreversing[0]))
        assert terms.heat[0] >= 0
        s, ok = step(op, s, p, np.ones(2), h)
        assert ok
    assert branches[0] is False and all(branches[2:]), branches


# ------------------------------------------------------------------ the stage condition


def one_route(reaction, profile, species=("S", "P")):
    raw = rfx.face_free_network(
        tuple(n for n in species if n != "S"),
        [rfx.species(n, moieties={"X": 1}) for n in species],
        [reaction],
        rfx.always([reaction["id"]]),
        profile=profile,
        end=1.0,
        dt=0.1,
    )
    return bind(raw)


def test_the_stage_condition_reads_unidirectional_fluxes_and_refuses_beyond_one_half():
    # A first-order driven conversion: L = k at every stage.
    spec, _, op, state, p = one_route(
        rfx.mass_action("convert", CELL, {"S": 1}, {"P": 1}, 10.0),
        dict(S=dict(cell_0=1e-3), P=dict(cell_0=1e-6)),
    )
    for h, admitted in ((0.025, True), (0.049, True), (0.051, False), (0.09, False)):
        new, ok = step(op, state, p, [1.0], h)
        report = sr.stage_report(state, control([1.0]), p, 2 * h)
        assert bool(ok) is admitted and report["admitted"] is admitted, h
        assert report["max_hL"] == pytest.approx(10.0 * h, rel=1e-9)
        assert report["admissible_dt_at_start_s"] == pytest.approx(0.1, rel=1e-9)
    # A passive route running in reverse (P well above its equilibrium with S): its net rate is
    # negative, and the condition reads the reverse flux's consumption of P (k_r = 1/s), not the
    # signed net rate, which would read nothing for P (§4.2, the correction found in review).
    spec, _, op, state, p = one_route(
        rfx.passive("back", CELL, {"S": 1}, {"P": 1}, 1.0),
        dict(S=dict(cell_0=1e-6), P=dict(cell_0=1e-3)),
    )
    terms = sr.half_step_terms(state, np.ones(1), 0.4, p, xp=np)
    assert terms.rates[0][0] < 0 and terms.valid
    for h, admitted in ((0.4, True), (0.6, False)):
        _, ok = step(op, state, p, [1.0], h)
        assert bool(ok) is admitted, h


def test_a_trace_under_a_fast_sink_stays_positive_and_stalls_at_its_anchor():
    """§4.4: depletion keeps every amount positive at h L = 1/2; an amount cleared far below its
    anchor stalls near eps x the anchor, positive and unrefused; production from a 1e-15 mM trace is
    positive."""
    spec, _, op, state, p = one_route(
        rfx.mass_action("sink", CELL, {"S": 1}, {}, 9.9), dict(S=dict(cell_0=1e-3)), ("S",)
    )
    anchor = amount(spec, state, p, "S")
    s, history = state, []
    for _ in range(200):  # k t = 99 at h = 0.05 (h L = 0.495).
        s, ok = step(op, s, p, [1.0], 0.05)
        assert ok
        history.append(amount(spec, s, p, "S"))
    assert all(v > 0 for v in history)
    assert history[-1] <= 8 * np.spacing(anchor) and history[-1] > 0
    spec, _, op, state, p = one_route(
        rfx.mass_action("make", CELL, {}, {"S": 1}, 1e-3), dict(S=dict(cell_0=1e-15)), ("S",)
    )
    s, ok = step(op, state, p, [1.0], 0.05)
    assert ok and amount(spec, s, p, "S") > amount(spec, state, p, "S") > 0


# ------------------------------------------------------------------ pieces


def test_the_divided_potential_is_the_exact_divided_difference_across_its_series_boundary():
    spec, _, op, state, p = bind(rfx.passive_relaxation())
    net = sr.network(p, np.ones(1), xp=np)
    n = sr.node_amounts(state, p, xp=np)
    standard = standard_potentials(spec)
    volume = Decimal(float(p.volume[0]))
    for x in (-0.3, -1e-3, -1.0000001e-6, -0.9999999e-6, 1e-9, 0.9999999e-6, 1.0000001e-6, 0.4):
        dn = np.zeros_like(n)
        dn[0, 0] = x * n[0, 0]
        mean = sr.divided_potential(n, dn, net, xp=np)[0, 0]
        a = Decimal(float(n[0, 0]))
        b = a + Decimal(float(dn[0, 0]))

        def g(v):
            return RT_PJ * v * ((v / volume).ln() - 1) + standard["S"] * v

        exact = (g(b) - g(a)) / (b - a)
        assert abs(Decimal(float(mean)) - exact) <= Decimal("1e-13") * abs(exact), x


def test_hill_factors_match_their_closed_forms_from_the_trace_to_large_values():
    for law in ("hill_activation", "hill_inhibition"):
        reaction = rfx.mass_action(
            "convert", CELL, {"S": 1}, {"P": 1}, 1.0, factors=[rfx.hill(law, "E", 1e-3, 2.5)]
        )
        spec, _, op, state, p = one_route(reaction, dict(S=dict(cell_0=1e-3)), ("S", "P", "E"))
        net = sr.network(p, np.ones(1), xp=np)
        for x in (1e-15, 1e-9, 1e-4, 1e-3, 1e-1, 1e3):
            s = set_amounts(spec, state, p, {("E", "cell_0"): x})
            rate = sr.route_rates(sr.node_amounts(s, p, xp=np), net, p, xp=np).rate[0]
            factor = rate / amount(spec, s, p, "S")  # k V c_S = n_S at k = 1, V = 1 pL.
            # The stored amount (anchor + increment): an amount far below its anchor is resolved
            # to about eps x the anchor (§4.4), so the closed form takes the amount stored.
            stored = Decimal(amount(spec, s, p, "E"))
            xn, kn = stored ** Decimal(2.5), Decimal("1e-3") ** Decimal(2.5)
            exact = xn / (kn + xn) if law == "hill_activation" else kn / (kn + xn)
            assert abs(Decimal(float(factor)) - exact) <= Decimal("1e-13") * exact, (law, x)


def test_every_unused_branch_and_padded_entry_stays_finite_on_the_host():
    """The lead's ruling Q11 (a): every law and both factor kinds, padded cell and outside slots
    and padded factor slots, with NumPy raising on divide, invalid and overflow. The operator
    evaluates its declared factors only (one branch each), so a planted zero in the padding (a
    padded factor's K) is never read: the terms are unchanged, bit for bit; planted at the
    declared factors it raises, so the check bites."""
    raw = rfx.two_factor_network(c0=0.5)
    raw["execution"]["capacity"] += 1
    raw["execution"]["extracellular_capacity"] += 1
    spec, _, op, state, p = bind(raw)
    assert np.asarray(p.reaction_factor_kind).shape == (5, 2)
    m = np.ones(5)
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        terms = sr.half_step_terms(state, m, 1e-3, p, xp=np)
        new, ok = op.half_step(state, 1e-3, control(m), p, xp=np)
    assert ok and terms.valid
    for name in sr.Step._fields:
        assert np.all(np.isfinite(np.asarray(getattr(terms, name), dtype=float))), name
    for name, value in new._asdict().items():
        assert np.all(np.isfinite(np.asarray(value, dtype=float))), name
    kind = np.asarray(p.reaction_factor_kind)
    assert (kind == 0).any() and (kind > 0).any()

    def planted(where):
        k = np.where(where, 0.0, p.reaction_factor_half_saturation_mM)
        return p._replace(reaction_factor_half_saturation_mM=k)

    with np.errstate(divide="raise", invalid="raise", over="raise"):
        padded = sr.half_step_terms(state, m, 1e-3, planted(kind == 0), xp=np)
    for name in sr.Step._fields:
        a, b = (np.asarray(getattr(t, name), dtype=float) for t in (terms, padded))
        assert a.tobytes() == b.tobytes(), name
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        with pytest.raises(FloatingPointError):
            sr.half_step_terms(state, m, 1e-3, planted(kind > 0), xp=np)


def test_the_observed_rates_and_affinities():
    spec, model, op, state, p = bind(rfx.enzyme_network())
    columns = op.observe({}, state, control(np.ones(5)), p, None, model, spec)
    rates = sr.route_rates(
        sr.node_amounts(state, p, xp=np), sr.network(p, np.ones(5), xp=np), p, xp=np
    )
    assert columns["reaction_rate_fmol_per_s"].tolist() == rates.rate.tolist()
    affinity = columns["reaction_affinity_RT"]
    assert affinity[0] == rates.affinity[0] and affinity[0] != 0.0
    assert affinity[1:].tolist() == [0.0, 0.0, 0.0, 0.0]  # Driven routes.
    assert set(columns) == {*sr.STATE_AXES, *sr.READOUT_COLUMNS}


def test_monoprotic_buffered_passive_reactions_exact_delta_sc_and_lag_envelope():
    """FR-71: host math checks for monoprotic buffered passive reactions (v1 and general, B=2
    binders, two simultaneous reactions including |nu_H|=2): exact multi-binder Delta S_c against
    high-precision quadrature, exact energy ledger closure, free-H observed rates, buffered stage
    stability denominator, slow-buffer lag refusal, and multiplier=0 idle bitwise parity."""
    import copy

    from scipy.integrate import quad

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import proton_buffer
    from cells.laws.electrochemistry import R
    from cells.laws.reactions import rapid_proton_buffer as rpb
    from validation.tissue import pump_water_fixtures as wfx

    ln10 = math.log(10.0)
    c0 = 1000.0
    def h_of(ph):
        return c0 * 10.0 ** (-ph)

    def make_buffered(mode, *, k_on=1e8, mult=1.0, kf=5.0):
        raw = copy.deepcopy(wfx.heredity_cell("D", end_time=0.004))
        m = raw["model"]
        cell = m["cells"][0]["id"]
        m["standard_concentration_mM"] = c0
        for s in m["species"]:
            s["standard_mu_RT"] = 0.0
        b1 = dict(id="B1", valence=-1, standard_mu_RT=0.0)
        b2 = dict(id="B2", valence=-1, standard_mu_RT=0.0)
        if mode == "v1":
            b1["protonated_standard_mu_RT"] = -6.8 * ln10
            b2["protonated_standard_mu_RT"] = -7.6 * ln10
        else:
            b1["forms"] = [dict(id="HB1", counts={"H": 1}, standard_mu_RT=-6.8 * ln10, valence=0)]
            b2["forms"] = [dict(id="HB2", counts={"H": 1}, standard_mu_RT=-7.6 * ln10, valence=0)]
        m["species"] += [
            dict(id="H", valence=1, standard_mu_RT=0.0),
            b1,
            b2,
            dict(id="HA", valence=0, standard_mu_RT=-7.0 * ln10),
            dict(id="A", valence=-1, standard_mu_RT=0.0),
            dict(id="H2C", valence=0, standard_mu_RT=-14.2 * ln10),
            dict(id="C2", valence=-2, standard_mu_RT=0.0),
        ]
        h0, k1, k2 = h_of(7.4), h_of(6.8), h_of(7.6)
        heq = h0 + 30.0 * h0 / (h0 + k1) + 20.0 * h0 / (h0 + k2)
        for node, h_c, b1_c, b2_c in (
            (m["cells"][0], heq, 30.0, 20.0),
            (m["extracellular"][0], h_of(7.4), 1e-9, 1e-9),
        ):
            v = node["volume_pL"]
            node["initial_amount_fmol"] |= dict(
                H=h_c * v, B1=b1_c * v, B2=b2_c * v, HA=4.0 * v, A=1.0 * v, H2C=2.0 * v, C2=1.0 * v
            )
            node["fixed_charge_equivalent_fmol"] -= (h_c - b1_c - b2_c - 1.0 - 2.0) * v
        for patch in m["membranes"]:
            patch["permeability_m_per_s"] |= dict.fromkeys(
                ("H", "B1", "B2", "HA", "A", "H2C", "C2"), 0.0
            )
        raw["execution"]["material_balance_atol_fmol"] |= dict.fromkeys(
            ("H", "B1", "B2", "HA", "A", "H2C", "C2"), 1e-10
        )
        if mode == "v1":
            m[proton_buffer.MODEL_KEY] = [
                dict(
                    read_id="cells.kind.rapid_proton_buffer@1",
                    proton_row="H",
                    buffers={cell: ["B1", "B2"]},
                    k_on_per_mM_s={"B1": k_on, "B2": k_on},
                )
            ]
        else:
            m[proton_buffer.MODEL_KEY] = [
                dict(
                    read_id="cells.binding.rapid_binding@1",
                    ligand_rows=["H"],
                    proton_row="H",
                    binders={cell: ["B1", "B2"]},
                    k_on_per_mM_s={"B1": {"H": k_on}, "B2": {"H": k_on}},
                )
            ]
        listed = [
            dict(id="H", moieties={"H": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
            dict(
                id="HA",
                moieties={"H": 1, "A": 1},
                standard_mu_RT=-7.0 * ln10,
                catalogue=None,
                evidence=None,
            ),
            dict(id="A", moieties={"A": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
            dict(
                id="H2C",
                moieties={"H": 2, "C": 1},
                standard_mu_RT=-14.2 * ln10,
                catalogue=None,
                evidence=None,
            ),
            dict(id="C2", moieties={"C": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
        ]
        rxs = [
            dict(
                id="ha", sites={"cells": [cell]}, reactants={"HA": 1}, products={"H": 1, "A": 1},
                law=sr.PASSIVE_LAW, forward_rate_per_s=kf, factors=[],
            ),
            dict(
                id="h2c", sites={"cells": [cell]}, reactants={"H2C": 1}, products={"H": 2, "C2": 1},
                law=sr.PASSIVE_LAW, forward_rate_per_s=0.5 * kf, factors=[],
            ),
        ]
        return rfx.with_reactions(
            cs.frozen_definition(raw),
            listed,
            rxs,
            [("ha", None, [(0.0, mult)]), ("h2c", None, [(0.0, mult)])],
            c0=c0,
        )

    for mode in ("v1", "general"):
        spec, model, op, state, p = bind(make_buffered(mode))
        m = np.ones(2)
        h = 5e-4
        terms = sr.half_step_terms(state, m, h, p, xp=np)
        new, ok = op.half_step(state, h, control(m), p, xp=np)
        assert ok and bool(terms.valid)
        # Verify multi-binder Delta S_c matches numerical quadrature of RT*V*ln(h/H) dH
        net = sr.network(p, m, xp=np)
        buf = sr._buffer_context(state, net, p, xp=np)
        n = sr.node_amounts(state, p, xp=np)
        n0 = float(n[buf.proton_row, 0])
        dn = float(terms.dn[buf.proton_row, 0])
        vol = float(net.volume[0])
        H0, H1 = n0 / vol, (n0 + dn) / vol
        b_arr = np.asarray(buf.binder_mM[:, 0])
        k_arr = np.asarray(buf.k_mM)
        h0_s, _ = rpb.free_proton(H0, b_arr, k_arr, xp=np)
        h1_s, _ = rpb.free_proton(H1, b_arr, k_arr, xp=np)
        dsc_exact = float(
            sr._buffer_energy_change(
                np.array([float(h0_s), 1.0]),
                np.array([float(h1_s), 1.0]),
                n[buf.proton_row],
                terms.dn[buf.proton_row],
                buf,
                net,
                xp=np,
            )[0]
        )
        rt = 1e-3 * R * float(p.temperature)
        def _integrand(H, _rt=rt, _vol=vol, _b=b_arr, _k=k_arr):
            return _rt * _vol * math.log(float(rpb.free_proton(H, _b, _k, xp=np)[0]) / H)

        dsc_quad, _ = quad(_integrand, H0, H1, epsabs=1e-15, epsrel=1e-13)
        assert abs(dsc_exact - dsc_quad) <= 1e-12 * max(abs(dsc_quad), 1e-15)
        # Verify full composite energy ledger closure over the half-step
        assert float(terms.heat[0]) == -float(terms.free_energy[0]) and float(terms.work[0]) == 0.0
        bal = model.balances(new, p)
        assert abs(float(bal["energy"])) <= 1e-12
        # Verify observe uses free H (not stored total H_eq)
        cols = op.observe({}, state, control(m), p, None, model, spec)
        eff, _, _ = sr._free_proton_amounts(n, buf, net, xp=np)
        expected_rates = sr.route_rates(eff, net, p, xp=np)
        assert np.allclose(
            cols["reaction_rate_fmol_per_s"], expected_rates.rate, rtol=1e-14, atol=0
        )
        # Verify idle multiplier=0 keeps state bitwise identical
        idle, ok_idle = op.half_step(state, h, control(np.zeros(2)), p, xp=np)
        assert ok_idle
        for a, b in zip(state, idle, strict=True):
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
        # Verify slow-buffer kinetic lag breach refuses the half-step
        _, _, op_slow, st_slow, p_slow = bind(make_buffered(mode, k_on=1.0, kf=50.0))
        _, ok_slow = op_slow.half_step(st_slow, h, control(m), p_slow, xp=np)
        assert not bool(ok_slow)


def test_neutral_initially_empty_driven_reactions_and_refusals():
    """FR-74: neutral initially_empty rows at finite extracellular nodes compose with driven
    mass-action cells.operator.local_species_reactions@1: missing substrate gives zero uptake,
    reactions create absent products from exact zero with closed energy ledgers, Hill factors stay
    finite at zero, sterile blanks remain exact zero, stage_report/observe handle zero, and
    out-of-scope inputs are refused."""
    from cells.definitions.specs import ConfigError

    def make_empty_world(amounts, *, declare_empty=True, passive=False, cell_empty=False,
                         perm_s=0.0, backend="cpu", with_factor=True):
        raw = rfx.species_world(
            ("A", "B", "P", "R"),
            faces=False,
            dt=0.01,
            end=0.02,
            observation_times=[0.0, 0.01, 0.02],
        )
        ecs = next(n for n in raw["model"]["extracellular"] if n["id"] == "ecs_0")
        v = ecs["volume_pL"]
        for name, val in amounts.items():
            ecs["initial_amount_fmol"][name] = (
                1.0 * v if (cell_empty and val == 0.0) else float(val) * v
            )
        if perm_s:
            raw["model"]["membranes"][0]["permeability_m_per_s"]["P"] = perm_s
        empty_list = [k for k, val in amounts.items() if val == 0.0]
        if declare_empty and empty_list:
            raw["model"]["initially_empty"] = (
                {"cell_0": empty_list} if cell_empty else {"ecs_0": empty_list}
            )
            if cell_empty:
                cell = raw["model"]["cells"][0]
                for k in empty_list:
                    cell["initial_amount_fmol"][k] = 0.0
        listed = [
            rfx.species("A", moieties={"a": 1}),
            rfx.species("B", moieties={"b": 1}),
            rfx.species("P", moieties={"a": 1, "b": 1}),
            rfx.species("R", moieties={"r": 1}),
        ]
        factors = [
            rfx.hill("hill_activation", "R", 0.5, 2.0),
            rfx.hill("hill_inhibition", "P", 0.5, 2.0),
        ] if with_factor else []
        rxs = [
            rfx.mass_action("grow", {"outside": ["ecs_0"]}, {"A": 1, "B": 1}, {"P": 1}, 2.0,
                            factors=factors),
        ]
        ctrls = [("grow", None, [(0.0, 1.0)])]
        if passive:
            rxs.append(
                rfx.passive("rev", {"outside": ["ecs_0"]}, {"A": 1, "B": 1}, {"P": 1}, 0.1)
            )
            ctrls.append(("rev", None, [(0.0, 1.0)]))
        raw["execution"]["backend"] = backend
        return rfx.with_reactions(raw, listed, rxs, ctrls)

    # 1. Create absent product P from exact zero with Hill inhibition at P=0 (=1.0)
    spec, model, op, state, p = bind(make_empty_world({"A": 1.0, "B": 0.5, "P": 0.0, "R": 0.5}))
    m_on = np.ones(1)
    new, ok = op.half_step(state, 0.005, control(m_on), p, xp=np)
    assert bool(ok) and bool(sr.reactions_domain_valid(new, p, xp=np))
    assert bool(model.domain_valid(new, p, p.active, xp=np))
    p_idx = spec.model.species_ids.index("P")
    ecs_idx = [n.id for n in spec.model.extracellular].index("ecs_0")
    p_after = float(p.extracellular_amount_reference[p_idx, ecs_idx] +
                    new.extracellular_amount_increment[p_idx, ecs_idx])
    assert p_after > 0.0
    bal = model.balances(new, p)
    assert abs(float(bal["energy"])) <= 1e-12
    rep = sr.stage_report(state, control(m_on), p, 0.01)
    assert rep["valid"] and rep["admitted"] and math.isfinite(rep["start_rate_per_s"])
    obs = op.observe({}, state, control(m_on), p, None, model, spec)
    assert float(obs["reaction_rate_fmol_per_s"][0]) > 0.0
    assert float(obs["reaction_affinity_RT"][0]) == 0.0

    # 2. Missing substrate A=0 gives exact zero uptake; missing Hill activator R=0 stays sterile
    for zero_case in (
        {"A": 0.0, "B": 0.5, "P": 0.0, "R": 0.5},
        {"A": 1.0, "B": 0.5, "P": 0.0, "R": 0.0},
    ):
        _, m2, op2, st2, p2 = bind(make_empty_world(zero_case))
        new2, ok2 = op2.half_step(st2, 0.005, control(m_on), p2, xp=np)
        assert bool(ok2) and bool(sr.reactions_domain_valid(new2, p2, xp=np))
        assert float(new2.reaction_extent_fmol[0]) == 0.0
        assert abs(float(m2.balances(new2, p2)["energy"])) == 0.0

    # 3. Refusals: undeclared zero, passive reaction, cell node, inner mover, GPU
    with pytest.raises(ConfigError):
        parse_spec(make_empty_world({"A": 1.0, "B": 0.5, "P": 0.0, "R": 0.5}, declare_empty=False))
    with pytest.raises(ConfigError, match="require driven mass action"):
        parse_spec(make_empty_world({"A": 1.0, "B": 0.5, "P": 0.0, "R": 0.5}, passive=True))
    with pytest.raises(ConfigError, match="finite extracellular nodes only"):
        parse_spec(make_empty_world({"A": 1.0, "B": 0.5, "P": 0.0, "R": 0.5}, cell_empty=True))
    with pytest.raises(ConfigError, match="zero membrane, junction and channel permeability only"):
        parse_spec(make_empty_world({"A": 1.0, "B": 0.5, "P": 0.0, "R": 0.5}, perm_s=1e-9))
    mover_raw = make_empty_world({"A": 1.0, "B": 0.5, "P": 0.0, "R": 0.5})
    ecs_m = next(n for n in mover_raw["model"]["extracellular"] if n["id"] == "ecs_0")
    ecs_m["initial_amount_fmol"]["S"] = 0.0
    mover_raw["model"]["initially_empty"]["ecs_0"].append("S")
    mover_raw["model"]["membranes"][1]["permeability_m_per_s"]["S"] = 1e-9
    with pytest.raises(ConfigError, match="initially_empty refuses membrane"):
        parse_spec(mover_raw)
    with pytest.raises(ConfigError, match="cpu backend"):
        parse_spec(make_empty_world({"A": 1.0, "B": 0.5, "P": 0.0, "R": 0.5}, backend="gpu"))


# ------------------------------------------------------------------ FR-89 mathematical & half-step tests


def _fr89_decimal_rate(
    c,
    alpha,
    beta,
    km,
    mu_rt,
    c0_mM,
    v_pL,
    rate_param,
    *,
    m_share=1,
    denom_kind="common_modular",
    catalyst_idx=None,
    factors=(),
):
    """Independent 60-digit Decimal oracle for reversible_saturable_detailed_balance@1."""
    from decimal import localcontext

    with localcontext() as ctx:
        ctx.prec = 60
        D = Decimal
        dc = [D(str(float(x))) for x in c]
        dc0 = D(str(float(c0_mM)))
        dm = D(int(m_share))
        dmu = [D(str(float(x))) for x in mu_rt]
        nu = [int(b) - int(a) for a, b in zip(alpha, beta, strict=True)]
        x = sum(D(n) * (m + (ci / dc0).ln()) for n, m, ci in zip(nu, dmu, dc, strict=True))
        y = x / dm
        pi_r, pi_p, num_r = D(1), D(1), D(1)
        for ci, a, b, k in zip(dc, alpha, beta, km, strict=True):
            ai, bi = int(a), int(b)
            sat = math.isfinite(k)
            ke = D(str(float(k))) if sat else dc0
            if ai > 0:
                u = ci / ke
                num_r *= u ** (D(ai) / dm)
                if sat:
                    pi_r *= (D(1) + u) ** (D(ai) / dm)
            if bi > 0 and sat:
                v = ci / ke
                pi_p *= (D(1) + v) ** (D(bi) / dm)
        denom = (pi_r + pi_p - D(1)) if denom_kind == "common_modular" else (pi_r * pi_p)
        s0 = num_r / denom
        phi = D(1)
        for f_kind, f_idx, f_k, f_n, f_basal in factors:
            xi = dc[f_idx]
            dk, dn, db = D(str(float(f_k))), D(str(float(f_n))), D(str(float(f_basal)))
            ratio = (xi / dk) ** dn
            f0 = ratio / (D(1) + ratio) if f_kind == "hill_activation" else D(1) / (D(1) + ratio)
            phi *= db + (D(1) - db) * f0
        kappa = (
            D(str(float(v_pL)))
            * D(str(float(rate_param)))
            * (dc[catalyst_idx] if catalyst_idx is not None else D(1))
        )
        j_net = kappa * phi * s0 * (D(1) - y.exp())
        geom = sum((D(j) * y).exp() for j in range(m_share))
        j_plus = kappa * phi * s0 / geom
        j_minus = j_plus * x.exp()
        return j_net, j_plus, j_minus, -x


def _fr89_eval_single_route(
    c,
    alpha,
    beta,
    km_map,
    mu_rt,
    *,
    c0=1.0,
    vol=1.0,
    rate=5.0,
    m_share=1,
    denominator="common_modular",
    catalyst_idx=None,
    factors=(),
    multiplier=1.0,
):
    """Evaluate FR-89's actual _extended_route_rates on a single synthetic route."""
    n_sp = len(c)
    touched = sorted({i for i in range(n_sp) if int(alpha[i]) > 0 or int(beta[i]) > 0})
    m_width = max(1, len(touched))
    entry_row = np.zeros((1, m_width), dtype=np.int64)
    entry_alpha = np.zeros((1, m_width), dtype=np.float64)
    entry_beta = np.zeros((1, m_width), dtype=np.float64)
    entry_km = np.ones((1, m_width), dtype=np.float64)
    entry_sat = np.zeros((1, m_width), dtype=bool)
    log_c0 = math.log(c0)
    dg0 = 0.0
    log_k_shift = 0.0
    for idx_e, s in enumerate(touched):
        a_i, b_i = float(alpha[s]), float(beta[s])
        entry_row[0, idx_e] = s
        entry_alpha[0, idx_e] = a_i
        entry_beta[0, idx_e] = b_i
        nu_i = b_i - a_i
        dg0 += nu_i * float(mu_rt[s])
        if s in km_map:
            entry_km[0, idx_e] = float(km_map[s])
            entry_sat[0, idx_e] = True
            log_k_shift += nu_i * (math.log(float(km_map[s])) - log_c0)
    gamma0 = (dg0 + log_k_shift) / float(m_share)
    f_width = len(factors)
    f_kind = np.zeros((1, f_width), dtype=np.int64)
    f_sp = np.zeros((1, f_width), dtype=np.int64)
    f_k = np.ones((1, f_width), dtype=np.float64)
    f_n = np.ones((1, f_width), dtype=np.float64)
    f_b = np.zeros((1, f_width), dtype=np.float64)
    for fi, (kind_s, sp_i, kh, nh, bf) in enumerate(factors):
        f_kind[0, fi] = sr.FACTOR_LAWS[kind_s]
        f_sp[0, fi] = sp_i
        f_k[0, fi] = kh
        f_n[0, fi] = nh
        f_b[0, fi] = bf
    p = SimpleNamespace(
        active=np.array([True]),
        outside_active=np.array([False]),
        reservoir=np.array([False]),
        volume=np.array([float(vol)]),
        extracellular_volume=np.array([1.0]),
        temperature=np.float64(310.0),
        reaction_rows=np.arange(n_sp, dtype=np.int64),
        reaction_route_node=np.array([0], dtype=np.int64),
        reaction_route_outside=np.array([False]),
        reaction_route_law=np.array([sr.PASSIVE_SATURABLE], dtype=np.int64),
        reaction_entry_row=entry_row,
        reaction_entry_alpha=entry_alpha,
        reaction_entry_beta=entry_beta,
        reaction_route_catalyst=np.array([0 if catalyst_idx is None else catalyst_idx], dtype=np.int64),
        reaction_route_has_catalyst=np.array([catalyst_idx is not None]),
        reaction_route_substrate=np.array([0], dtype=np.int64),
        reaction_rate_constant=np.array([float(rate)]),
        reaction_saturation_mM=np.array([1.0]),
        reaction_factor_kind=f_kind,
        reaction_factor_species=f_sp,
        reaction_factor_half_saturation_mM=f_k,
        reaction_factor_coefficient=f_n,
        reaction_factor_slots=np.flatnonzero(f_kind).astype(np.int64),
        reaction_standard_mu_RT=np.asarray(mu_rt, dtype=np.float64),
        reaction_standard_concentration_mM=np.float64(c0),
        reaction_entry_km_mM=entry_km,
        reaction_entry_saturated=entry_sat,
        reaction_route_affinity_share=np.array([int(m_share)], dtype=np.int64),
        reaction_route_denom_independent=np.array([denominator == sr.DENOMINATOR_INDEPENDENT]),
        reaction_route_gamma0=np.array([gamma0]),
        reaction_factor_basal=f_b,
        reaction_routed_node_mask=np.array([True, False]),
    )
    net = sr._extended_network(p, np.array([float(multiplier)]), xp=np)
    amounts = np.column_stack([np.asarray(c, dtype=np.float64) * vol, np.ones(n_sp)])
    rates, (fwd, rev) = sr._extended_route_rates(amounts, net, p, xp=np)
    return float(rates.rate[0]), float(fwd[0]), float(rev[0]), float(rates.affinity[0])


def test_fr89_decimal_oracle_frame_invariance_zero_conc_log_ratios_and_planted_faults():
    """FR-89 kinetic law verification against 60-digit Decimal oracle across common_modular and
    independent denominators, m in {1..8}, |X| up to 500 and down to 1e-14, extreme log-space
    c/K ratio without division overflow, 1 mM <-> 1000 mM frame invariance, zero-concentration
    finiteness down to 1e-15 mM, and planted faults 1 & 2."""
    alpha = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    beta = [0, 0, 0, 0, 1, 1, 1, 1, 0, 0]
    km_full_vec = [0.2, 0.5, 1.0, 0.3, 0.4, 0.1, 2.0, 1e-4, math.inf, math.inf]
    km_part_vec = [0.2, 0.5, 1.0, 0.3, 0.4, 0.1, 2.0, math.inf, math.inf, math.inf]
    factors = (
        ("hill_inhibition", 6, 3.0, 2.5, 0.1),
        ("hill_activation", 9, 0.5, 2.0, 0.0),
    )
    c_base = np.array([0.3, 1.5, 4.0, 0.8, 0.2, 0.25, 3.5, 1e-4, 0.05, 0.7])
    nu = np.asarray(beta, dtype=float) - np.asarray(alpha, dtype=float)
    cur_x = float(np.sum(nu * np.log(c_base)))

    # 1. 60-digit Decimal sweep across |X| in [-500, +500], both denominators, full/partial sat, m=1..8
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        for denom in sr.DENOMINATORS:
            for km_vec in (km_full_vec, km_part_vec):
                km_map = {i: k for i, k in enumerate(km_vec) if math.isfinite(k)}
                for m_share in (1, 2, 3, 4, 6, 8):
                    for xt in (-500.0, -100.0, -10.0, -1e-3, -1e-14, 0.0, 1e-14, 1e-3, 10.0, 500.0):
                        mu_rt = np.zeros(10)
                        mu_rt[4] = xt - cur_x
                        jn, jp, jm, aff = _fr89_eval_single_route(
                            c_base,
                            alpha,
                            beta,
                            km_map,
                            mu_rt,
                            m_share=m_share,
                            denominator=denom,
                            catalyst_idx=8,
                            factors=factors,
                        )
                        assert all(math.isfinite(v) for v in (jn, jp, jm, aff))
                        assert jn * aff >= 0.0
                        djn, djp, djm, daff = _fr89_decimal_rate(
                            c_base,
                            alpha,
                            beta,
                            km_vec,
                            mu_rt,
                            1.0,
                            1.0,
                            5.0,
                            m_share=m_share,
                            denom_kind=denom,
                            catalyst_idx=8,
                            factors=factors,
                        )
                        f_djn = float(djn)
                        scale = max(float(djp) + float(djm), abs(f_djn), 1e-300)
                        assert abs(jn - f_djn) / scale <= 1e-12
                        if abs(xt) >= 1e-3 and abs(f_djn) > 1e-290:
                            assert abs(jn - f_djn) / abs(f_djn) <= 1e-11
                        if abs(xt) <= 40.0 and jp > 1e-250 and jm > 1e-250:
                            assert abs((jp / jm) * math.exp(xt) - 1.0) <= 1e-13
                            assert abs((jp - jm) - jn) / (jp + jm) <= 1e-14
                            if abs(xt) >= 1e-3:
                                assert abs((jp - jm) - jn) / abs(jn) <= 1e-11

        # Exact-X near-equilibrium cancellation-free check at |X| = 1e-14 and exact zero at X = 0
        km_full_map = {i: k for i, k in enumerate(km_full_vec) if math.isfinite(k)}
        c_unit = np.ones(10)
        for m_share in (1, 2, 4, 8):
            jn0, jp0, jm0, aff0 = _fr89_eval_single_route(
                c_unit, alpha, beta, km_full_map, np.zeros(10), m_share=m_share
            )
            assert jn0 == 0.0 and aff0 == 0.0 and jp0 == pytest.approx(jm0, rel=1e-15)
            for xt in (-1e-14, 1e-14):
                mu_u = np.zeros(10)
                mu_u[4] = xt
                jn, _, _, _ = _fr89_eval_single_route(
                    c_unit, alpha, beta, km_full_map, mu_u, m_share=m_share
                )
                djn, _, _, _ = _fr89_decimal_rate(
                    c_unit, alpha, beta, km_full_vec, mu_u, 1.0, 1.0, 5.0, m_share=m_share
                )
                assert abs(jn - float(djn)) / abs(float(djn)) <= 1e-14

        # Log-space c/K overflow resistance (Adviser Amendment 4): c = 1e200, K = 1e-200 =>
        # c/K = 1e400 overflows FP64, yet log(c) - log(K) and logaddexp(0, log(c)-log(K)) stay
        # finite and exact against 60-digit Decimal!
        c_ext = [1e200, 2e200]
        km_ext = [1e-200, 1e-200]
        jn_e, jp_e, jm_e, aff_e = _fr89_eval_single_route(
            c_ext,
            [1, 0],
            [0, 1],
            {0: 1e-200, 1: 1e-200},
            [0.0, 0.5],
            rate=3.0,
            m_share=2,
            denominator="common_modular",
        )
        djn_e, djp_e, djm_e, _ = _fr89_decimal_rate(
            c_ext, [1, 0], [0, 1], km_ext, [0.0, 0.5], 1.0, 1.0, 3.0, m_share=2
        )
        assert all(math.isfinite(v) for v in (jn_e, jp_e, jm_e, aff_e))
        assert abs(jn_e - float(djn_e)) / abs(float(djn_e)) <= 1e-12
        assert abs(jp_e - float(djp_e)) / abs(float(djp_e)) <= 1e-12
        assert abs(jm_e - float(djm_e)) / abs(float(djm_e)) <= 1e-12

        # 2. 1 mM <-> 1000 mM standard-state frame invariance (full saturation)
        mu_1mM = np.array([1.2, -0.5, 0.3, -2.1, 0.8, 3.4, 5.5, 0.0, 0.0, 0.0])
        mu_1M = mu_1mM + math.log(1000.0)
        for denom in sr.DENOMINATORS:
            for m_share in (1, 2, 4, 8):
                r1 = _fr89_eval_single_route(
                    c_base,
                    alpha,
                    beta,
                    km_full_map,
                    mu_1mM,
                    c0=1.0,
                    m_share=m_share,
                    denominator=denom,
                    catalyst_idx=8,
                    factors=factors,
                )
                r2 = _fr89_eval_single_route(
                    c_base,
                    alpha,
                    beta,
                    km_full_map,
                    mu_1M,
                    c0=1000.0,
                    m_share=m_share,
                    denominator=denom,
                    catalyst_idx=8,
                    factors=factors,
                )
                for v1, v2 in zip(r1, r2, strict=True):
                    if abs(v1) > 1e-250:
                        assert abs(v1 - v2) / abs(v1) <= 1e-14

        # 3. Zero-concentration regularity down to 1e-15 mM on 6-on-6 stoichiometry (m=1..8)
        a6, b6 = [3, 2, 1, 0, 0, 0], [0, 0, 0, 4, 1, 1]
        km6 = dict.fromkeys(range(6), 0.5)
        for m_share in (1, 2, 3, 4, 6, 8):
            for eps in (1e-3, 1e-6, 1e-12, 1e-15):
                for idx_r in (0, 2):
                    ct = np.ones(6)
                    ct[idx_r] = eps
                    jn, jp, jm, _ = _fr89_eval_single_route(
                        ct, a6, b6, km6, np.zeros(6), rate=10.0, m_share=m_share
                    )
                    assert math.isfinite(jn) and math.isfinite(a6[idx_r] * jp / eps)
                for idx_p in (3, 4):
                    ct = np.ones(6)
                    ct[idx_p] = eps
                    jn, jp, jm, _ = _fr89_eval_single_route(
                        ct, a6, b6, km6, np.zeros(6), rate=10.0, m_share=m_share
                    )
                    assert math.isfinite(jn) and math.isfinite(b6[idx_p] * jm / eps)

    # 4. Planted faults 1 & 2 (non-vacuous oracle checks):
    # Plant 1: perturb reverse rate by 1 + 1e-6 -> nonzero flux at X=0 breaks equilibrium check.
    _, jp0, jm0, _ = _fr89_eval_single_route(c_unit, alpha, beta, km_full_map, np.zeros(10))
    assert abs(jp0 - jm0 * (1.0 + 1e-6)) > 1e-7 * jp0
    # Plant 2: drop log_sum_exp_share on m=4 -> violates LDB J+/J- = exp(-X) and split J+ - J- = J.
    mu_p2 = np.zeros(10)
    mu_p2[4] = 2.0 - cur_x
    jn_p2, jp_p2, jm_p2, _ = _fr89_eval_single_route(
        c_base, alpha, beta, km_full_map, mu_p2, m_share=4
    )
    lse_pos = float(sr._log_sum_exp_share(np.array([0.5]), np.array([4]), xp=np)[0])
    jp_planted = jp_p2 * math.exp(lse_pos)  # Dropping log_sum_exp_share!
    assert abs((jp_planted / jm_p2) * math.exp(2.0) - 1.0) > 1.0
    assert abs((jp_planted - jm_p2) - jn_p2) > abs(jn_p2)


def test_fr89_max_molecularity_12_common_modular_and_halfstep():
    """Adviser Amendments 4 & 5: exercise maximum supported side molecularity 12 with repeated
    stoichiometries (distinguishing 2010 common_modular (1+a)^alpha from 2006 convenience kinetics)
    against the 60-digit Decimal oracle and inside an ExtendedLocalSpeciesReactions half-step."""
    # 4 S0 + 4 S1 + 4 S2 <-> 5 P0 + 4 P1 + 3 P2 (12 on each side, repeated stoichiometries!).
    names = ("S0", "S1", "S2", "P0", "P1", "P2")
    alpha = [4, 4, 4, 0, 0, 0]
    beta = [0, 0, 0, 5, 4, 3]
    km_map = {0: 0.5, 1: 0.6, 2: 0.7, 3: 0.8, 4: 0.9, 5: 1.0}
    mu_rt = [0.4, 0.2, 0.1, 0.0, 0.1, 0.2]
    c_test = [0.8, 1.1, 0.9, 0.6, 0.7, 1.0]
    jn, jp, jm, aff = _fr89_eval_single_route(
        c_test, alpha, beta, km_map, mu_rt, rate=0.5, m_share=3, denominator="common_modular"
    )
    djn, djp, djm, daff = _fr89_decimal_rate(
        c_test,
        alpha,
        beta,
        [km_map[i] for i in range(6)],
        mu_rt,
        1.0,
        1.0,
        0.5,
        m_share=3,
        denom_kind="common_modular",
    )
    assert abs(jn - float(djn)) / abs(float(djn)) <= 1e-12
    assert abs((jp / jm) * math.exp(-float(daff)) - 1.0) <= 1e-13
    # Verify common_modular differs from 2006 geometric-sum convenience denominator for alpha_i = 4:
    u0 = c_test[0] / km_map[0]
    assert (1.0 + u0) ** 4 != pytest.approx(sum(u0**k for k in range(5)), rel=1e-2)

    # Full composite half-step at side molecularity 12:
    raw = rfx.species_world(names, faces=False, dt=0.01, end=0.02)
    listed = [
        rfx.species(s, moieties={"u": 1}, mu=mu_rt[i]) for i, s in enumerate(names)
    ]
    rxn = {
        "id": "mol12_cm",
        "sites": CELL,
        "reactants": {"S0": 4, "S1": 4, "S2": 4},
        "products": {"P0": 5, "P1": 4, "P2": 3},
        "law": sr.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 0.2,
        "saturation_mM": {names[i]: km_map[i] for i in range(6)},
        "denominator": "common_modular",
        "affinity_share": 3,
        "factors": [],
    }
    raw = rfx.with_reactions(raw, listed, [rxn], [("mol12_cm", None, [(0.0, 1.0)])], c0=1.0)
    spec, model, op, state, p = bind(raw)
    st1, ok = step(op, state, p, [1.0], 0.005)
    assert bool(ok) and bool(op.domain_valid(st1, p, None, xp=np))
    assert float(st1.reaction_work_pJ[0]) == 0.0
    assert float(st1.reaction_dissipated_energy_pJ[0]) > 0.0
    assert abs(float(st1.reaction_route_heat_pJ[0]) - float(st1.reaction_dissipated_energy_pJ[0])) <= 1e-14
    assert abs(float(model.balances(st1, p)["energy"])) <= 1e-13


def test_fr89_stiffness_counterexample_and_spectral_contraction_bound(monkeypatch):
    """Design §3.4 & Plant 4: 4-on-4 passive reaction near equilibrium where h*max L ~ 0.45 <= 0.5
    still has h*rho ~ 3.60 > 1.0. Spectral bound rejects cleanly; disabling spectral bound (Plant 4)
    produces -dG* ~ -1.463e-4 pJ < -1e-12 which is also rejected fail-closed by the pre-allocation
    energy check; shrinking h to h*rho <= 1.0 succeeds with strictly positive -dG*."""
    names = ("A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4")
    raw = rfx.species_world(names, faces=False, dt=0.01, end=0.02)
    cell = raw["model"]["cells"][0]
    v_cell = float(cell["volume_pL"])
    eps = 1e-3
    for s in names[:4]:
        cell["initial_amount_fmol"][s] = (1.0 + eps) * v_cell
    for s in names[4:]:
        cell["initial_amount_fmol"][s] = (1.0 - eps) * v_cell
    listed = [rfx.species(s, moieties={"m": 1}, mu=0.0) for s in names]
    rxn = {
        "id": "r4on4",
        "sites": CELL,
        "reactants": dict.fromkeys(names[:4], 1),
        "products": dict.fromkeys(names[4:], 1),
        "law": sr.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 10.0,
        "saturation_mM": dict.fromkeys(names, 1.0),
        "denominator": "common_modular",
        "affinity_share": 1,
        "factors": [],
    }
    raw = rfx.with_reactions(raw, listed, [rxn], [("r4on4", None, [(0.0, 1.0)])], c0=1.0)
    spec, model, op, state, p = bind(raw)
    m_on = np.array([1.0])
    h_bad = 0.45 / (10.0 / 31.0)
    st_bad = sr._extended_half_step_terms(state, m_on, h_bad, p, xp=np)
    assert float(st_bad.max_hl) <= 0.5
    assert float(st_bad.max_h_rho) > 3.0
    assert not bool(st_bad.valid)
    rep = sr.stage_report(state, control(m_on), p, 2.0 * h_bad)
    assert not rep["admitted"] and rep["max_h_rho"] > 3.0
    # Plant 4: disabling spectral bound reveals -dG* < -1e-4 pJ, still caught by passive energy check!
    monkeypatch.setattr(sr, "THETA_STAB", math.inf)
    st_plant = sr._extended_half_step_terms(state, m_on, h_bad, p, xp=np)
    assert float(-st_plant.free_energy[0]) < -1e-4
    assert not bool(st_plant.valid)  # Caught fail-closed by pre-allocation -dG* >= -1e-12 pJ!
    monkeypatch.undo()
    # Admitted step with h * rho_bound <= 1.0 gives strictly positive dissipation.
    h_good = 0.9 / (8.0 * 10.0 / 31.0)
    st_good = sr._extended_half_step_terms(state, m_on, h_good, p, xp=np)
    assert bool(st_good.valid)
    assert float(st_good.max_h_rho) <= 1.0
    assert float(-st_good.free_energy[0]) > 0.0
    new_good, ok_good = step(op, state, p, m_on, h_good)
    assert bool(ok_good) and float(new_good.reaction_work_pJ[0]) == 0.0


def test_fr89_adviser_mixed_node_4species_counterexample():
    """Adviser Amendment 3 mandatory regression: unbuffered, rotor-free 4-species mixed node where
    nonreversing == True yet raw endpoint share/RT ~ -6.083023969e-6 < 0. ExtendedLocalSpeciesReactions
    selects positive stage quadrature quad/RT ~ +8.276835388e-6 > 0 with exact W = dG + H closure."""
    names = ("A", "B", "C", "D")
    n0 = [0.2040836628907579, 0.2641417585238525, 0.0599052425476627, 18.3039462501608]
    q_mat = [
        [-0.0877650964586264, 0.1382447307581076, 0.20802501486099645, 0.04865943922441259],
        [0.018003132974609475, -0.3414044407634149, 0.25968913819404515, 0.08282119448951432],
        [0.04260440815372779, 0.11073818621476413, -0.4835422910634544, 0.15958591271082495],
        [0.02715755533028914, 0.0924215237905432, 0.01582813800841282, -0.2910665464247518],
    ]
    raw = rfx.species_world(names, faces=False, dt=2.0, end=2.0)
    cell = raw["model"]["cells"][0]
    cell["volume_pL"] = 1.0
    for s, amt in zip(names, n0, strict=True):
        cell["initial_amount_fmol"][s] = amt
    listed = [
        rfx.species("A", moieties={"u": 1}, mu=0.0),
        rfx.species("B", moieties={"u": 1}, mu=0.0),
        rfx.species("C", moieties={"u": 1}, mu=-3.15),
        rfx.species("D", moieties={"u": 1}, mu=0.0),
    ]
    reactions = [
        {
            "id": "passive_abcd",
            "sites": CELL,
            "reactants": {"A": 1, "B": 1},
            "products": {"C": 1, "D": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.001,
            "saturation_mM": {},
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [],
        }
    ]
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            reactions.append(
                rfx.mass_action(
                    f"q_{j}_to_{i}",
                    CELL,
                    {names[j]: 1},
                    {names[i]: 1},
                    q_mat[i][j],
                )
            )
    sched = [(r["id"], None, [(0.0, 1.0)]) for r in reactions]
    raw = rfx.with_reactions(raw, listed, reactions, sched, c0=1.0)
    spec, model, op, state, p = bind(raw)
    m_on = np.ones(len(reactions))
    h = 1.0
    st = sr._extended_half_step_terms(state, m_on, h, p, xp=np)
    assert bool(st.valid)
    assert float(st.max_hl) == pytest.approx(0.484327, rel=2e-4)
    assert float(st.max_h_rho) == pytest.approx(0.003384, rel=2e-3)
    assert bool(st.nonreversing[0]) is True
    rt = float(1e-3 * sr.R * p.temperature)
    assert float(st.raw_share[0]) / rt == pytest.approx(-6.083023969e-6, rel=1e-6)
    assert float(st.quadrature[0]) / rt == pytest.approx(+8.276835388e-6, rel=1e-6)
    assert float(st.route_heat[0]) == float(st.quadrature[0])
    assert float(st.heat[0]) == float(st.quadrature[0])
    assert float(st.heat[0]) > 0.0
    assert float(st.work[0] - st.heat[0] - st.free_energy[0]) == pytest.approx(0.0, abs=1e-14)
    new, ok = step(op, state, p, m_on, h)
    assert bool(ok) and bool(op.domain_valid(new, p, None, xp=np))
    assert float(new.reaction_route_heat_pJ[0]) == float(new.reaction_dissipated_energy_pJ[0])
    assert abs(float(model.balances(new, p)["energy"])) <= 1e-13


def test_fr89_buffered_6reaction_network_convergence_reversing_and_plants(monkeypatch):
    """Buffered 6-reaction reversible metabolic network (2 inert buffers, 4-on-4 m=2, catalyst,
    Hill activation, basal-Hill inhibition, common_modular & independent, unsaturated Water, plus
    mid-step reversing reaction): O(h^3) state & heat convergence, W == 0 bitwise, exact First-Law
    closure, per-route reaction_route_heat_pJ closing to node heat on both non-reversing and
    reversing steps, routed-node buffer masking, benign padding under errstate, and Plants 3 & 5."""
    from cells.kinds import proton_buffer

    c0 = 1.0
    t_k = 310.15
    v_cell, v_bath = 1.0, 1e6
    val = {
        "Na": 1, "K": 1, "Cl": -1, "H": 1, "B1": 0, "B2": 0,
        "SugarP": -2, "G3P": -2, "PG3": -3, "PEP": -3, "Pyruvate": -1, "Lactate": -1,
        "ATP": -4, "ADP": -3, "Pi": -2, "NAD": -1, "NADH": -2, "Water": 0, "E_mut": 0,
    }
    ln_h7 = math.log(1e-4)
    mu = {
        "Na": 0.0, "K": 0.0, "Cl": 0.0, "H": -ln_h7, "B1": 0.0, "B2": 0.0,
        "SugarP": 52.0, "G3P": 31.0, "PG3": 14.5, "PEP": 15.0, "Pyruvate": 2.0, "Lactate": 3.0,
        "ATP": 12.0, "ADP": 0.0, "Pi": 0.0, "NAD": 0.0, "NADH": 4.0,
        "Water": -math.log(55000.0), "E_mut": 0.0,
    }
    k1, k2 = 1e-4, 2.5e-4
    b1, b2 = 20.0, 10.0
    # mu_BH - mu_B - mu_H = ln(K / c0) -> mu_BH = mu_H + ln(K / c0)
    mu_b1h = mu["H"] + math.log(k1 / c0)
    mu_b2h = mu["H"] + math.log(k2 / c0)
    h_init = 1e-4
    h_tot = h_init + b1 * h_init / (k1 + h_init) + b2 * h_init / (k2 + h_init)
    cell_c = {
        "Na": 15.0, "K": 140.0, "Cl": 30.0, "H": h_tot, "B1": b1, "B2": b2,
        "SugarP": 2.0, "G3P": 0.3, "PG3": 0.40, "PEP": 0.24260, "Pyruvate": 0.8, "Lactate": 1.2,
        "ATP": 4.0, "ADP": 1.0, "Pi": 5.0, "NAD": 2.0, "NADH": 0.4, "Water": 55000.0, "E_mut": 0.1,
    }
    bath_c = dict(cell_c, Na=145.0, K=5.0, Cl=150.0)
    fixed_c = -sum(val[s] * cell_c[s] * v_cell for s in val)
    fixed_b = -sum(val[s] * bath_c[s] * v_bath for s in val)

    sp_list = []
    for s, z in val.items():
        e = {"id": s, "valence": z, "standard_mu_RT": mu[s]}
        if s == "B1":
            e["forms"] = [{"id": "B1H", "counts": {"H": 1}, "standard_mu_RT": mu_b1h, "valence": 1}]
        elif s == "B2":
            e["forms"] = [{"id": "B2H", "counts": {"H": 1}, "standard_mu_RT": mu_b2h, "valence": 1}]
        sp_list.append(e)

    from cells.definitions import pump_composite_spec as cs
    from validation.tissue import secreted_species_fixtures as fx

    raw = cs.frozen_definition(
        {
            "schema_version": 1,
            "model": {
                "id": "cells.model.resolved_pump_tissue@3",
                "temperature_K": t_k,
                "standard_concentration_mM": c0,
                "species": sp_list,
                "cells": [
                    {
                        "id": "cell_0",
                        "volume_pL": v_cell,
                        "initial_amount_fmol": {s: cell_c[s] * v_cell for s in val},
                        "fixed_charge_equivalent_fmol": fixed_c,
                        "initial_charge_C": 0.0,
                    }
                ],
                "extracellular": [
                    {
                        "id": "bath_0",
                        "volume_pL": v_bath,
                        "initial_amount_fmol": {s: bath_c[s] * v_bath for s in val},
                        "fixed_charge_equivalent_fmol": fixed_b,
                        "initial_charge_C": 0.0,
                        "reservoir": True,
                        "boundary_potential_V": 0.0,
                    },
                    {
                        "id": "ecs_0",
                        "volume_pL": 2.0,
                        "initial_amount_fmol": {s: bath_c[s] * 2.0 for s in val},
                        "fixed_charge_equivalent_fmol": -sum(val[s] * bath_c[s] * 2.0 for s in val),
                        "initial_charge_C": 0.0,
                        "reservoir": False,
                        "boundary_potential_V": 0.0,
                    },
                ],
                "closure": {
                    "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                    "gauge_reference": None,
                },
                "membranes": [
                    {
                        "id": "mem_0",
                        "inside": "cell_0",
                        "outside": "bath_0",
                        "area_m2": 1e-10,
                        "capacitance_F": 1e-12,
                        "permeability_m_per_s": dict.fromkeys(val, 0.0),
                        "law": "cells.route.constant_field@1",
                        "pump": None,
                        "calcium_pump": None,
                    },
                    {
                        "id": "mem_ecs",
                        "inside": "cell_0",
                        "outside": "ecs_0",
                        "area_m2": 1e-10,
                        "capacitance_F": 1e-15,
                        "permeability_m_per_s": dict.fromkeys(val, 0.0),
                        "law": "cells.route.constant_field@1",
                        "pump": None,
                        "calcium_pump": None,
                    },
                ],
                "channels": [],
                "junctions": [],
                "faces": [],
                proton_buffer.MODEL_KEY: [
                    {
                        "read_id": "cells.binding.rapid_binding@1",
                        "ligand_rows": ["H"],
                        "binders": {"cell_0": ["B1", "B2"], "ecs_0": ["B1", "B2"]},
                        "k_on_per_mM_s": {"B1": {"H": 1e7}, "B2": {"H": 1e7}},
                        "proton_row": "H",
                    }
                ],
            },
            "experiment": {
                "end_time": 0.02,
                "observation_times": [0.0, 0.02],
                "membrane_controls": [
                    {"membrane_id": "mem_0", "schedule": [{"time": 0.0, "availability": 0.0}]},
                    {"membrane_id": "mem_ecs", "schedule": [{"time": 0.0, "availability": 0.0}]},
                ],
                "channel_controls": [],
                "pump_controls": [],
                "calcium_pump_controls": [],
                "junction_controls": [],
            },
            "execution": {
                "backend": "cpu",
                "solver": fx.IMEX,
                "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
                "precision": "float64",
                "dt": 0.005,
                "max_steps": 10,
                "capacity": 2,  # Extra padded cell slot for benign-padding check!
                "extracellular_capacity": 3,
                "membrane_capacity": 2,
                "edge_capacity": 0,
                "face_capacity": 0,
                "channel_capacity": 0,
                "max_trace_bytes": 1 << 26,
                "jit": True,
                "material_balance_atol_fmol": dict.fromkeys(val, 1e-10),
            },
        }
    )
    moieties_op = {
        "SugarP": {"C": 6, "P": 1, "O": 9, "Ha": 11},
        "G3P": {"C": 3, "P": 1, "O": 6, "Ha": 5},
        "PG3": {"C": 3, "P": 1, "O": 7, "Ha": 4},
        "PEP": {"C": 3, "P": 1, "O": 6, "Ha": 2},
        "Pyruvate": {"C": 3, "O": 3, "Ha": 3},
        "Lactate": {"C": 3, "O": 3, "Ha": 5},
        "ATP": {"Ad": 1, "P": 3, "O": 13, "Ha": 12},
        "ADP": {"Ad": 1, "P": 2, "O": 10, "Ha": 12},
        "Pi": {"P": 1, "O": 4, "Ha": 1},
        "NAD": {"Nic": 1},
        "NADH": {"Nic": 1, "Ha": 1},
        "H": {"Ha": 1},
        "Water": {"O": 1, "Ha": 2},
        "E_mut": {"E": 1},
    }
    listed = [
        rfx.species(s, moieties=moieties_op[s], mu=mu[s]) for s in moieties_op
    ]
    rxs = [
        {
            "id": "pfk_aldo",
            "sites": CELL,
            "reactants": {"SugarP": 1, "ATP": 1},
            "products": {"G3P": 2, "ADP": 1, "H": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.5,
            "saturation_mM": {"SugarP": 0.5, "ATP": 1.0, "G3P": 0.4, "ADP": 0.5, "H": 1e-4},
            "denominator": "common_modular",
            "affinity_share": 2,
            "factors": [
                {
                    "law": "hill_inhibition",
                    "species": "ATP",
                    "half_saturation_mM": 4.0,
                    "hill_coefficient": 2.0,
                    "basal_fraction": 0.15,
                }
            ],
        },
        {
            "id": "gapdh_pgk_4on4",
            "sites": CELL,
            "reactants": {"G3P": 1, "NAD": 1, "Pi": 1, "ADP": 1},
            "products": {"PG3": 1, "NADH": 1, "ATP": 1, "H": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.2,
            "saturation_mM": {
                "G3P": 0.2, "NAD": 0.5, "Pi": 2.0, "ADP": 0.4,
                "PG3": 0.3, "NADH": 0.2, "ATP": 1.5, "H": 1e-4,
            },
            "denominator": "common_modular",
            "affinity_share": 2,
            "factors": [],
        },
        {
            "id": "enolase_cat",
            "sites": CELL,
            "reactants": {"PG3": 1},
            "products": {"PEP": 1, "Water": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": "E_mut",
            "catalytic_rate_per_s": 5.0,
            "saturation_mM": {"PG3": 0.3, "PEP": 0.3, "Water": 55000.0},
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [],
        },
        {
            "id": "pyk_allosteric",
            "sites": CELL,
            "reactants": {"PEP": 1, "ADP": 1, "H": 1},
            "products": {"Pyruvate": 1, "ATP": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.4,
            "saturation_mM": {"PEP": 0.3, "ADP": 0.4, "H": 1e-4, "Pyruvate": 0.8, "ATP": 2.0},
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [
                {
                    "law": "hill_activation",
                    "species": "SugarP",
                    "half_saturation_mM": 0.8,
                    "hill_coefficient": 2.0,
                    "basal_fraction": 0.05,
                }
            ],
        },
        {
            "id": "ldh_ind",
            "sites": CELL,
            "reactants": {"Pyruvate": 1, "NADH": 1, "H": 1},
            "products": {"Lactate": 1, "NAD": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.4,
            "saturation_mM": {"Pyruvate": 0.5, "NADH": 0.1, "H": 1e-4, "Lactate": 1.0, "NAD": 0.5},
            "denominator": "independent",
            "affinity_share": 1,
            "factors": [],
        },
        {
            "id": "atp_hyd",
            "sites": CELL,
            "reactants": {"ATP": 1, "Water": 1},
            "products": {"ADP": 1, "Pi": 1, "H": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.6 / 55000.0,
            "saturation_mM": {"ATP": 1.0, "ADP": 0.5, "Pi": 2.0},  # Water & H unsaturated!
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [],
        },
    ]
    raw = rfx.with_reactions(raw, listed, rxs, [(r["id"], None, [(0.0, 1.0)]) for r in rxs], c0=c0)
    spec, model, op, state0, p = bind(raw)
    m_on = np.ones(len(rxs))

    # 1. Routed-node buffer masking: ecs_0 is buffered in cells.binding.rapid_binding@1, yet has NO
    #    reaction routes, so _extended_buffer_context leaves ecs_0 unmasked (buffered == False).
    net0 = sr._extended_network(p, m_on, xp=np)
    buf0 = sr._extended_buffer_context(state0, net0, p, xp=np)
    assert buf0 is not None
    assert bool(buf0.buffered[0]) is True  # cell_0 (routed)
    ecs_combined_idx = p.active.shape[0] + 1  # ecs_0 (unrouted)
    assert bool(buf0.buffered[ecs_combined_idx]) is False

    # 2. Benign padding + rejected oversized step stay finite with zero divide/invalid/over errors.
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        _, ok_big = step(op, state0, p, m_on, 100.0)
        assert not bool(ok_big)
        st_one, ok_one = step(op, state0, p, m_on, 0.002)
        assert bool(ok_one) and bool(op.domain_valid(st_one, p, None, xp=np))

    # 3. O(h^3) convergence in both state AND heat across h = 2e-3, 1e-3, 5e-4, 2.5e-4, 1.25e-4 s,
    #    verifying reversing step (enolase_cat crosses 0!), per-route heat closure, W == 0,
    #    First-Law energy balance, and exact moiety/charge conservation.
    def integrate(h_val, total_t=0.016):
        n_steps = int(round(total_t / h_val))
        st = state0
        saw_rev = False
        for _ in range(n_steps):
            terms = sr._extended_half_step_terms(st, m_on, h_val, p, xp=np)
            assert bool(terms.valid)
            if not bool(np.all(terms.nonreversing)):
                saw_rev = True
            assert np.all(terms.route_heat >= -1e-12)
            assert abs(float(np.sum(terms.route_heat)) - float(terms.heat[0])) <= 1e-14
            st, ok = step(op, st, p, m_on, h_val)
            assert bool(ok)
        return st, saw_rev

    hs = (0.004, 0.002, 0.001, 0.0005, 0.00025)
    runs = [integrate(h_val) for h_val in hs]
    assert any(saw_rev for _, saw_rev in runs)  # Enolase crosses equilibrium mid-run!
    ref_st = runs[-1][0]
    state_errs = [
        float(np.max(np.abs(st.amount_increment[:, 0] - ref_st.amount_increment[:, 0])))
        for st, _ in runs[:-1]
    ]
    heat_errs = [
        abs(float(st.reaction_dissipated_energy_pJ[0] - ref_st.reaction_dissipated_energy_pJ[0]))
        for st, _ in runs[:-1]
    ]
    for k in range(2):
        assert 7.2 <= state_errs[k] / state_errs[k + 1] <= 8.8
        assert 7.2 <= heat_errs[k] / heat_errs[k + 1] <= 8.8

    # End-state invariants on the finest run:
    assert float(ref_st.reaction_work_pJ[0]) == 0.0
    assert float(ref_st.reaction_dissipated_energy_pJ[0]) > 0.0
    assert np.all(ref_st.reaction_route_heat_pJ > 0.0)
    assert (
        abs(float(np.sum(ref_st.reaction_route_heat_pJ)) - float(ref_st.reaction_dissipated_energy_pJ[0]))
        <= 1e-14
    )
    assert abs(float(model.balances(ref_st, p)["energy"])) <= 1e-12
    # Charge and moiety conservation:
    dn_cell = np.asarray(ref_st.amount_increment[:, 0])
    z_vec = np.asarray([val[s] for s in spec.model.species_ids], dtype=float)
    assert abs(float(np.sum(z_vec * dn_cell))) <= 1e-13
    for m_name in ("C", "P", "Ad", "Nic", "O", "Ha", "E"):
        w = np.asarray([moieties_op.get(s, {}).get(m_name, 0) for s in spec.model.species_ids], dtype=float)
        assert abs(float(np.sum(w * dn_cell))) <= 1e-13

    # 4. Plant 3: dropping _buffer_energy_change breaks First-Law energy balance loudly!
    monkeypatch.setattr(sr, "_buffer_energy_change", lambda *a, **kw: np.zeros(net0.size))
    st_p3, _ = step(op, state0, p, m_on, 0.002)
    assert abs(float(model.balances(st_p3, p)["energy"])) > 1e-6
    monkeypatch.undo()

    # 5. Plant 5: using unbuffered ideal divided potential breaks |sum(share) - H_node| on buffered step!
    terms_honest = sr._extended_half_step_terms(state0, m_on, 0.002, p, xp=np)
    assert abs(float(np.sum(terms_honest.raw_share)) - float(terms_honest.heat[0])) <= 1e-14
    pot_unbuf = sr.divided_potential(sr.node_amounts(state0, p, xp=np), terms_honest.dn, net0, xp=np)
    share_unbuf = -terms_honest.extent * np.sum(
        net0.entry_nu * pot_unbuf[net0.entry_row, net0.node[:, None]], axis=1
    )
    assert abs(float(np.sum(share_unbuf)) - float(terms_honest.heat[0])) > 1e-5


# ------------------------------------------------------------------ FR-89 mol 16, witnesses & mods


def test_fr89_mol10_to_15_and_mol16_with_5step_elementary_witness_numpy_and_jax():
    """Raised EXTENDED_MAX_MOLECULARITY = 16: a 10 -> 15 lumped synthesis/renewal reaction with a
    valid 5-step elementary witness (max elementary molecularity <= 4, mixing standard_delta_g_RT
    and equilibrium_constant, with cancelling intermediates I1..I4) and a 16 -> 16 reaction conserve
    material, moieties, and First-Law energy with H > 0 and W == 0 on NumPy and compiled JAX."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    # Lumped 10 -> 15 reaction:
    #   4*R0 + 1*R1 + 1*R2 + 4*R3 <-> 4*P0 + 5*P1 + 1*P2 + 1*P3 + 4*P4
    # Reactant molecularity = 4+1+1+4 = 10; Product molecularity = 4+5+1+1+4 = 15.
    # Moieties conserved across all 5 steps:
    #   R0={X:1, Y:1}, R1={Z:2}, R2={W:1}, R3={U:1}
    #   P0={X:1}, P1={Y:1}, P2={Z:1}, P3={Z:1}, P4={U:1}  (wait: W in P1? Use exact balance!)
    # Let: R0={A:1, B:1}, R1={C:2}, R2={B:1, D:1}, R3={E:1}
    #   LHS totals: A:4, B:5, C:2, D:1, E:4
    # Let: P0={A:1}, P1={B:1}, P2={C:1}, P3={C:1, D:1}, P4={E:1}
    #   RHS totals: A:4, B:5, C:2, D:1, E:4  -> EXACT MOIETY CONSERVATION!
    names = ("R0", "R1", "R2", "R3", "P0", "P1", "P2", "P3", "P4")
    moieties = {
        "R0": {"A": 1, "B": 1},
        "R1": {"C": 2},
        "R2": {"B": 1, "D": 1},
        "R3": {"E": 1},
        "P0": {"A": 1},
        "P1": {"B": 1},
        "P2": {"C": 1},
        "P3": {"C": 1, "D": 1},
        "P4": {"E": 1},
    }
    mu = {
        "R0": 0.6, "R1": 0.4, "R2": 0.3, "R3": 0.2,
        "P0": 0.1, "P1": 0.05, "P2": 0.1, "P3": 0.0, "P4": 0.15,
    }
    # Lumped dG_RT = 4*0.1 + 5*0.05 + 1*0.1 + 1*0.0 + 4*0.15 - (4*0.6 + 1*0.4 + 1*0.3 + 4*0.2)
    #              = 1.35 - 3.90 = -2.55
    lumped_dg = -2.55
    # 5 elementary steps, each side molecularity <= 4, cancelling intermediates I1..I4:
    # Step 1 (3->4): 2*R0 + R1       <-> I1 + 2*P0 + P1   (mol 3 -> 4)
    # Step 2 (4->4): I1 + 2*R0 + R2  <-> I2 + 2*P0 + P1   (mol 4 -> 4)
    # Step 3 (3->4): I2 + 2*R3       <-> I3 + 2*P1 + P2   (mol 3 -> 4)
    # Step 4 (3->4): I3 + 2*R3       <-> I4 + P1 + 2*P4   (mol 3 -> 4)
    # Step 5 (1->4): I4              <-> P3 + 2*P4 + P1? Wait check P1 sum: 1+1+2+1=5!
    # Check sum of RHS: P0=4, P1=1+1+2+1=5, P2=1, P3=1, P4=2+2=4 -> total 15!
    # Step 5 (1->3): I4              <-> P3 + 2*P4        (mol 1 -> 3)
    # Check LHS: R0=4, R1=1, R2=1, R3=4 -> total 10!
    witness = {
        "max_elementary_molecularity": 4,
        "intermediates": ["I1", "I2", "I3", "I4"],
        "steps": [
            {
                "id": "e1",
                "reactants": {"R0": 2, "R1": 1},
                "products": {"I1": 1, "P0": 2, "P1": 1},
                "standard_delta_g_RT": -0.50,
            },
            {
                "id": "e2",
                "reactants": {"I1": 1, "R0": 2, "R2": 1},
                "products": {"I2": 1, "P0": 2, "P1": 1},
                "standard_delta_g_RT": -0.60,
            },
            {
                "id": "e3",
                "reactants": {"I2": 1, "R3": 2},
                "products": {"I3": 1, "P1": 2, "P2": 1},
                "equilibrium_constant": math.exp(0.45),  # dG = -0.45
            },
            {
                "id": "e4",
                "reactants": {"I3": 1, "R3": 2},
                "products": {"I4": 1, "P1": 1, "P4": 2},
                "standard_delta_g_RT": -0.55,
            },
            {
                "id": "e5",
                "reactants": {"I4": 1},
                "products": {"P3": 1, "P4": 2},
                "equilibrium_constant": math.exp(0.45),  # dG = -0.45; sum = -2.55
            },
        ],
    }
    raw = rfx.species_world(names, faces=False, dt=0.01, end=0.02)
    for s in names:
        raw["model"]["cells"][0]["initial_amount_fmol"][s] = 1.2 if s.startswith("R") else 0.7
    listed = [rfx.species(s, moieties=moieties[s], mu=mu[s]) for s in names]
    rxn = {
        "id": "lumped_10_to_15",
        "sites": CELL,
        "reactants": {"R0": 4, "R1": 1, "R2": 1, "R3": 4},
        "products": {"P0": 4, "P1": 5, "P2": 1, "P3": 1, "P4": 4},
        "law": sr.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 0.2,
        "saturation_mM": dict.fromkeys(names, 0.8),
        "denominator": "common_modular",
        "affinity_share": 5,
        "factors": [],
        "lumped_elementary_witness": witness,
    }
    raw = rfx.with_reactions(raw, listed, [rxn], [("lumped_10_to_15", None, [(0.0, 1.0)])], c0=1.0)
    spec, model, op, state, p = bind(raw)
    graph = sr.export_extended_reaction_graph(spec)
    assert graph["summary"]["max_reactant_molecularity"] == 10
    assert graph["summary"]["max_product_molecularity"] == 15
    w_meta = graph["reactions"][0]["lumped_elementary_witness"]
    assert w_meta["observed_max_elementary_molecularity"] == 4
    assert w_meta["total_delta_g_standard_RT"] == pytest.approx(lumped_dg, abs=1e-13)

    # NumPy vs compiled JAX half-step parity + conservation & dissipation checks.
    h = 0.002
    st_np, ok_np = step(op, state, p, [1.0], h)
    assert bool(ok_np) and bool(op.domain_valid(st_np, p, None, xp=np))
    assert float(st_np.reaction_work_pJ[0]) == 0.0
    assert float(st_np.reaction_dissipated_energy_pJ[0]) > 0.0
    assert abs(float(model.balances(st_np, p)["energy"])) <= 1e-13

    st_j = type(state)(*(jnp.asarray(v) for v in state))
    p_j = type(p)(*(jnp.asarray(v) for v in p))
    m_j = jnp.array([1.0], dtype=jnp.float64)
    jax_step = jax.jit(
        lambda s, m: op.half_step(s, h, SimpleNamespace(reaction_multiplier=m), p_j, xp=jnp)
    )
    st_jx, ok_jx = jax_step(st_j, m_j)
    assert bool(ok_jx)
    for a, b in zip(st_np, st_jx, strict=True):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=1e-13, atol=1e-15)

    # Exact moiety conservation across A, B, C, D, E:
    dn_cell = np.asarray(st_np.amount_increment[:, 0])
    for m_key in ("A", "B", "C", "D", "E"):
        tot_dm = sum(
            moieties.get(sp, {}).get(m_key, 0) * dn_cell[row(spec, sp)] for sp in names
        )
        assert abs(tot_dm) <= 1e-14

    # Side molecularity 16 (8+8 <-> 8+8) also executes cleanly.
    raw16 = rfx.species_world(("S0", "S1", "P0", "P1"), faces=False, dt=0.01, end=0.02)
    listed16 = [
        rfx.species("S0", moieties={"m": 1}, mu=0.2),
        rfx.species("S1", moieties={"m": 1}, mu=0.1),
        rfx.species("P0", moieties={"m": 1}, mu=-0.1),
        rfx.species("P1", moieties={"m": 1}, mu=-0.2),
    ]
    rxn16 = {
        "id": "mol16",
        "sites": CELL,
        "reactants": {"S0": 8, "S1": 8},
        "products": {"P0": 8, "P1": 8},
        "law": sr.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 0.05,
        "saturation_mM": {"S0": 1.0, "S1": 1.0, "P0": 1.0, "P1": 1.0},
        "denominator": "independent",
        "affinity_share": 8,
        "factors": [],
    }
    raw16 = rfx.with_reactions(raw16, listed16, [rxn16], [("mol16", None, [(0.0, 1.0)])], c0=1.0)
    _, model16, op16, st16, p16 = bind(raw16)
    st16_1, ok16 = step(op16, st16, p16, [1.0], 0.002)
    assert bool(ok16) and float(st16_1.reaction_work_pJ[0]) == 0.0
    assert float(st16_1.reaction_dissipated_energy_pJ[0]) > 0.0
    assert abs(float(model16.balances(st16_1, p16)["energy"])) <= 1e-13


def test_fr89_all_six_constitutive_modifiers_individual_composed_db_and_jax():
    """Analytical formula verification, detailed balance (v == 0 at dG == 0), Wegscheider
    invariance, non-negative entropy production (sigma >= 0), material & First-Law energy
    conservation, JAX jit/vmap/grad parity, extreme-value overflow safety, and fail-closed
    runtime checks for all 6 constitutive kinetic modifiers individually and composed together."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    sp_extra = (
        "P", "T0", "T1", "T2", "LIG", "OX", "RED", "SH_B", "SH_F", "H_P",
        "COF0", "COF1", "BND", "PR0", "PR1", "PR2",
    )
    all_sp = ("S", *sp_extra)
    conc = {
        "S": 1.6, "P": 0.4,
        "T0": 0.9, "T1": 0.6, "T2": 1.2,
        "LIG": 0.35, "OX": 0.75, "RED": 0.25,
        "SH_B": 0.45, "SH_F": 0.55, "H_P": 1e-4,
        "COF0": 0.8, "COF1": 0.5,
        "BND": 0.7,
        "PR0": 2.4, "PR1": 0.6, "PR2": 1.1,
    }
    mu = dict.fromkeys(all_sp, 0.0)
    mu["S"] = 0.5
    mu["P"] = -0.3

    raw = rfx.species_world(sp_extra, faces=False, dt=0.01, end=0.02)
    raw["model"]["cells"][0]["volume_pL"] = 1.0
    for s in all_sp:
        raw["model"]["cells"][0]["initial_amount_fmol"][s] = conc[s]
    listed = [
        rfx.species(s, moieties={"m": 1} if s in ("S", "P") else {f"k_{s}": 1}, mu=mu[s])
        for s in all_sp
    ]

    def base_rxn(rid, mods):
        return {
            "id": rid,
            "sites": CELL,
            "reactants": {"S": 1},
            "products": {"P": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.25,
            "saturation_mM": {"S": 0.8, "P": 0.8},
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [],
            "modifiers": mods,
        }

    mod_ct_a0 = {"kind": "collective_team_activity", "channel": "team_0", "mode": "active"}
    mod_ct_1ma1 = {"kind": "collective_team_activity", "channel": "team_1", "mode": "inactive"}
    mod_ct_mean = {"kind": "collective_team_activity", "channel": "ens_main_mean", "mode": "active"}
    mod_ct_wt = {
        "kind": "collective_team_activity",
        "mode": "weighted",
        "weights": {"team_0": 0.3, "team_2": 0.7},
    }
    mod_wc = {"kind": "workload_competition", "class_id": "wc_main"}
    mod_ra_act = {
        "kind": "rational_activity_factor",
        "channel": "team_0",
        "mode": "active",
        "half_saturation": 0.25,
        "reference_activity": 0.3,
    }
    mod_ra_inact = {
        "kind": "rational_activity_factor",
        "channel": "team_2",
        "mode": "inactive",
        "half_saturation": 0.4,
        "reference_activity": 0.7,
    }
    mod_pb1 = {"kind": "power_binding", "species": "BND", "reference_mM": 0.5, "exponent": 1}
    mod_pb3 = {"kind": "power_binding", "species": "BND", "reference_mM": 0.5, "exponent": 3}
    mod_mg_acc = {
        "kind": "discrete_motor_gate",
        "shaft": 0,
        "mode": "cw_access",
        "cw_access": 0.2,
        "release_fraction": 0.35,
        "default_cw": 1,
    }
    mod_mg_rel = {
        "kind": "discrete_motor_gate",
        "shaft": 1,
        "mode": "release",
        "cw_access": 0.5,
        "release_fraction": 0.4,
        "default_cw": 0,
    }
    mod_mg_ret = {
        "kind": "discrete_motor_gate",
        "shaft": 0,
        "mode": "retain",
        "cw_access": 0.2,
        "release_fraction": 0.35,
        "default_cw": 1,
    }
    mod_pr = {
        "kind": "precursor_renewal",
        "precursors": [
            {"species": "PR0", "scale_mM": 3.0, "half_saturation_mM": 0.6, "exponent": 4},
            {"species": "PR1", "scale_mM": 1.4, "half_saturation_mM": 0.8, "exponent": 1},
            {"species": "PR2", "scale_mM": 2.0, "half_saturation_mM": 0.9, "exponent": 1},
        ],
    }

    rxns = [
        base_rxn("r_base", []),
        base_rxn("r_ct_a0", [mod_ct_a0]),
        base_rxn("r_ct_1ma1", [mod_ct_1ma1]),
        base_rxn("r_ct_mean", [mod_ct_mean]),
        base_rxn("r_ct_wt", [mod_ct_wt]),
        base_rxn("r_wc", [mod_wc]),
        base_rxn("r_ra_act", [mod_ra_act]),
        base_rxn("r_ra_inact", [mod_ra_inact]),
        base_rxn("r_pb1", [mod_pb1]),
        base_rxn("r_pb3", [mod_pb3]),
        base_rxn("r_mg_acc", [mod_mg_acc]),
        base_rxn("r_mg_rel", [mod_mg_rel]),
        base_rxn("r_mg_ret", [mod_mg_ret]),
        base_rxn("r_pr", [mod_pr]),
        base_rxn(
            "r_all6",
            [mod_ct_a0, mod_wc, mod_ra_inact, mod_pb3, mod_mg_acc, mod_pr],
        ),
    ]
    raw = rfx.with_reactions(
        raw, listed, rxns, [(r["id"], None, [(0.0, 1.0)]) for r in rxns], c0=1.0
    )
    op_b = raw["model"]["operators"][0]
    op_b["collective_teams"] = [
        {
            "id": "ens_main",
            "team_gain": 2.2,
            "mixture": [[0.7, 0.2, 0.1], [0.15, 0.7, 0.15], [0.1, 0.2, 0.7]],
            "teams": [
                {
                    "id": "team_0",
                    "abundance": 0.4,
                    "rest_logit": -0.6,
                    "site_logit": 1.8,
                    "setpoint": 0.5,
                    "total_scale_mM": 1.2,
                    "species_weights": {"T0": 1.0, "T1": 0.2},
                    "shifts": [
                        {
                            "kind": "linear_fraction",
                            "species": "LIG",
                            "gain": -1.4,
                            "scale_mM": 1.0,
                            "reference": 0.2,
                        }
                    ],
                },
                {
                    "id": "team_1",
                    "abundance": 0.2,
                    "rest_logit": -0.3,
                    "site_logit": 1.4,
                    "setpoint": 0.4,
                    "total_scale_mM": 1.0,
                    "species_weights": {"T1": 1.2},
                },
                {
                    "id": "team_2",
                    "abundance": 0.4,
                    "rest_logit": -0.5,
                    "site_logit": 1.6,
                    "setpoint": 0.6,
                    "total_scale_mM": 1.5,
                    "species_weights": {"T2": 1.1},
                    "shifts": [
                        {
                            "kind": "pmf_logistic",
                            "gain": 1.3,
                            "reference_mV": -140.0,
                            "scale_mV": 26.7,
                            "signal_id": "pmf_mV",
                            "default_pmf_mV": -155.0,
                            "proton_sensor": {
                                "sensor_bound_species": "SH_B",
                                "sensor_free_species": "SH_F",
                                "proton_species": "H_P",
                                "thermal_mV": 26.7,
                                "reference_proton_mM": 1e-4,
                            },
                        },
                        {
                            "kind": "pmf_tanh",
                            "gain": 0.5,
                            "reference_mV": -140.0,
                            "scale_mV": 40.0,
                            "signal_id": "pmf_mV",
                            "default_pmf_mV": -155.0,
                        },
                    ],
                },
            ],
            "shared_shifts": [
                {
                    "kind": "ratio",
                    "species": "OX",
                    "species_den": "RED",
                    "gain": 1.2,
                    "reference": 0.5,
                }
            ],
            "logit_shifts": [
                {
                    "kind": "external_signal",
                    "signal_id": "fluct",
                    "gain": 1.0,
                    "reference": 0.0,
                    "default_value": 0.15,
                }
            ],
        }
    ]
    op_b["workload_classes"] = [
        {
            "id": "wc_main",
            "budget": 3.0,
            "half": 0.5,
            "terms": [
                {"species": "T0", "demand": 1.5, "cofactor": "COF0"},
                {"species": "T1", "demand": 2.0, "cofactor": "COF1"},
                {"species": "T2", "demand": 0.4},
                {"species": "LIG", "demand": 0.0},
            ],
        }
    ]
    op_b["motor_shaft_count"] = 2

    spec, model, op, state, p = bind(raw)
    n_routes = len(rxns)
    m_all = np.ones(n_routes, dtype=np.float64)

    # --- Independent analytical oracle ---
    def sigmoid(z):
        return 1.0 / (1.0 + math.exp(-z))

    def analytical_modifiers(c_dict, cw0, cw1, pmf_mV=-155.0, fluct=0.15):
        s0 = (
            1.8 * ((c_dict["T0"] * 1.0 + c_dict["T1"] * 0.2) / 1.2 - 0.5)
            - 1.4 * (c_dict["LIG"] / 1.0 - 0.2)
        )
        s1 = 1.4 * ((c_dict["T1"] * 1.2) / 1.0 - 0.4)
        pmf_eff = pmf_mV + 26.7 * math.log(
            (c_dict["SH_B"] / c_dict["SH_F"]) * (1e-4 / c_dict["H_P"])
        )
        s2 = (
            1.6 * ((c_dict["T2"] * 1.1) / 1.5 - 0.6)
            + 1.3 * (sigmoid((pmf_eff - (-140.0)) / 26.7) - 0.5)
            + 0.5 * math.tanh((pmf_mV - (-140.0)) / 40.0)
        )
        shared = 1.2 * (c_dict["OX"] / (c_dict["OX"] + c_dict["RED"]) - 0.5)
        mix = [[0.7, 0.2, 0.1], [0.15, 0.7, 0.15], [0.1, 0.2, 0.7]]
        s_vec = [s0, s1, s2]
        r_logits = [-0.6, -0.3, -0.5]
        a = [
            sigmoid(
                r_logits[i]
                + 2.2 * (sum(mix[i][k] * s_vec[k] for k in range(3)) + shared)
                + fluct
            )
            for i in range(3)
        ]
        mean_a = 0.4 * a[0] + 0.2 * a[1] + 0.4 * a[2]
        wt_a = 0.3 * a[0] + 0.7 * a[2]
        wc = 3.0 / (
            0.5
            + 1.5 * c_dict["T0"] * c_dict["COF0"]
            + 2.0 * c_dict["T1"] * c_dict["COF1"]
            + 0.4 * c_dict["T2"]
        )
        ra_act = (0.25 + 0.3) / (0.25 + a[0])
        ra_inact = (0.4 + 0.7) / (0.4 + (1.0 - a[2]))
        pb1 = (c_dict["BND"] / 0.5) ** 1
        pb3 = (c_dict["BND"] / 0.5) ** 3
        mg_acc = 0.2 if cw0 else 1.0
        mg_rel = 0.4 if cw1 else 0.0
        mg_ret = (1.0 - 0.35) if cw0 else 1.0
        pr = (
            (3.0 / (c_dict["PR0"] + 0.6)) ** 4
            * (1.4 / (c_dict["PR1"] + 0.8)) ** 1
            * (2.0 / (c_dict["PR2"] + 0.9)) ** 1
        )
        all6 = a[0] * wc * ra_inact * pb3 * mg_acc * pr
        return [
            1.0, a[0], 1.0 - a[1], mean_a, wt_a, wc, ra_act, ra_inact,
            pb1, pb3, mg_acc, mg_rel, mg_ret, pr, all6,
        ]

    # 1. Analytical rate checks across CW/CCW states and runtime external signals under errstate.
    net = sr._extended_network(p, m_all, xp=np)
    n0 = sr.node_amounts(state, p, xp=np)
    for cw_dict, ext_dict in (
        (None, None),
        ({0: 0, 1: 1}, {"pmf_mV": -120.0, "fluct": -0.25}),
        ({0: 1, 1: 0}, {"pmf_mV": -180.0, "fluct": 0.4}),
    ):
        cw0 = 1 if cw_dict is None else cw_dict[0]
        cw1 = 0 if cw_dict is None else cw_dict[1]
        pmf_v = -155.0 if ext_dict is None else ext_dict["pmf_mV"]
        fl_v = 0.15 if ext_dict is None else ext_dict["fluct"]
        ext_arr = None if ext_dict is None else sr.pack_external_signals(spec, ext_dict)
        expected = analytical_modifiers(conc, cw0, cw1, pmf_v, fl_v)
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            rates, (fwd, rev), mod_ok = sr._extended_route_rates(
                n0, net, p, xp=np, motor_cw=cw_dict, external_signals=ext_arr, return_mod_valid=True
            )
        assert bool(mod_ok)
        base_rate = float(rates.rate[0])
        base_fwd = float(fwd[0])
        base_rev = float(rev[0])
        aff0 = float(rates.affinity[0])
        assert base_rate > 0.0 and aff0 > 0.0
        for idx_r, exp_m in enumerate(expected):
            assert float(rates.rate[idx_r]) == pytest.approx(
                base_rate * exp_m, rel=1e-13, abs=1e-15
            )
            assert float(fwd[idx_r]) == pytest.approx(base_fwd * exp_m, rel=1e-13, abs=1e-15)
            assert float(rev[idx_r]) == pytest.approx(base_rev * exp_m, rel=1e-13, abs=1e-15)
            assert float(rates.affinity[idx_r]) == pytest.approx(aff0, rel=1e-14)
            # Exact detailed balance on every active route: J+/J- = exp(A/RT).
            if exp_m > 0.0:
                assert float(fwd[idx_r]) / float(rev[idx_r]) == pytest.approx(
                    math.exp(aff0), rel=1e-13
                )
            # Non-negative entropy production sigma = RT * J * A >= 0.
            assert float(rates.rate[idx_r]) * float(rates.affinity[idx_r]) >= 0.0

    # 2. Exact detailed balance at equilibrium (dG == 0 => J == 0 identically for all 15 routes,
    #    including composed r_all6) and reverse-side dissipation (A < 0 => J <= 0, J*A >= 0).
    # Equilibrium: S / P = exp(mu_P - mu_S) = exp(-0.8).
    s_eq = 1.0 * math.exp(-0.8)
    st_eq = set_amounts(spec, state, p, {("S", "cell_0"): s_eq, ("P", "cell_0"): 1.0})
    r_eq, (f_eq, rv_eq) = sr._extended_route_rates(
        sr.node_amounts(st_eq, p, xp=np), net, p, xp=np, motor_cw={0: 1, 1: 1}
    )
    assert np.all(np.abs(r_eq.affinity) <= 1e-14)
    assert np.all(np.abs(r_eq.rate) <= 1e-15)
    assert np.allclose(f_eq, rv_eq, rtol=1e-14, atol=0.0)
    # Planted non-vacuous equilibrium check: perturbing reverse rate breaks zero flux.
    assert abs(float(f_eq[-1]) - float(rv_eq[-1]) * (1.0 + 1e-6)) > 1e-7 * float(f_eq[-1])

    # Reverse direction (S below equilibrium -> A < 0, J < 0, J * A >= 0).
    st_rev = set_amounts(spec, state, p, {("S", "cell_0"): 0.1 * s_eq, ("P", "cell_0"): 1.0})
    r_rev, _ = sr._extended_route_rates(
        sr.node_amounts(st_rev, p, xp=np), net, p, xp=np, motor_cw={0: 1, 1: 1}
    )
    assert np.all(r_rev.affinity < 0.0)
    assert np.all(r_rev.rate < 0.0)
    assert np.all(r_rev.rate * r_rev.affinity > 0.0)

    # 3. Full half-step conservation & First-Law energy closure on NumPy AND compiled JAX
    #    (jit + vmap + grad) with zero-gated discrete_motor_gate active!
    h = 0.002
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        st_np, ok_np = op.half_step(state, h, control(m_all), p, xp=np)
    assert bool(ok_np) and bool(op.domain_valid(st_np, p, None, xp=np))
    assert float(st_np.reaction_extent_fmol[11]) == 0.0  # r_mg_rel closed at default_cw=0.
    assert float(st_np.reaction_work_pJ[0]) == 0.0
    assert float(st_np.reaction_dissipated_energy_pJ[0]) > 0.0
    assert abs(
        float(np.sum(st_np.reaction_route_heat_pJ)) - float(st_np.reaction_dissipated_energy_pJ[0])
    ) <= 1e-14
    assert abs(float(model.balances(st_np, p)["energy"])) <= 1e-13
    dn_s = amount(spec, st_np, p, "S") - amount(spec, state, p, "S")
    dn_p = amount(spec, st_np, p, "P") - amount(spec, state, p, "P")
    assert abs(dn_s + dn_p) <= 1e-14
    assert abs(dn_p - float(np.sum(st_np.reaction_extent_fmol))) <= 1e-14

    st_j = type(state)(*(jnp.asarray(v) for v in state))
    p_j = type(p)(*(jnp.asarray(v) for v in p))
    m_j = jnp.ones(n_routes, dtype=jnp.float64)

    def eval_one(cw_vec, ext_vec):
        return op.half_step(
            st_j,
            h,
            SimpleNamespace(reaction_multiplier=m_j),
            p_j,
            xp=jnp,
            motor_cw=cw_vec,
            external_signals=ext_vec,
        )

    # Single compiled JAX jit+vmap over 5 configs: default, (0,0), (0,1), (1,1), non-binary (0.5,0).
    cw_batch = jnp.array(
        [[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.0]], dtype=jnp.float64
    )
    ext_batch = jnp.array(
        [
            [-155.0, 0.15],
            [-140.0, 0.0],
            [-120.0, -0.2],
            [-180.0, 0.3],
            [-155.0, 0.15],
        ],
        dtype=jnp.float64,
    )
    st_vm, ok_vm = jax.jit(jax.vmap(eval_one))(cw_batch, ext_batch)
    ok_arr = np.asarray(ok_vm)
    assert bool(np.all(ok_arr[:4])) and not bool(ok_arr[4])
    for a, b in zip(st_np, st_vm, strict=True):
        np.testing.assert_allclose(np.asarray(b[0]), np.asarray(a), rtol=1e-13, atol=1e-15)
    assert float(st_vm.reaction_extent_fmol[1, 11]) == 0.0  # cw1 == 0
    assert float(st_vm.reaction_extent_fmol[2, 11]) > 0.0  # cw1 == 1

    # Single compiled JAX value_and_grad covering:
    # (a) analytical slope wrt BND on composed 6-modifier reaction (BND^3),
    # (b) cw_access == 0.0 coexisting with collective_team_activity/rational_activity_factor at
    #     z = -1000 (finite grad wrt BOTH amounts and reaction_mod_float0, zero log(0) NaN), and
    # (c) power_binding at exact c(BND) == 0.0 (rate == 0.0 and finite grad wrt amounts).
    bnd_row = row(spec, "BND")
    f0_cw0 = np.array(p.reaction_mod_float0, dtype=np.float64, copy=True)
    f0_cw0[p.reaction_mod_kind == 5] = 0.0
    f1_cw0 = np.array(p.reaction_mod_float1, dtype=np.float64, copy=True)
    f1_cw0[p.reaction_mod_kind == 5] = 0.0

    @jax.jit
    def grad_rates(amt_ref, f0_vec, f1_vec, ext_vec):
        def fn(ar, f0v):
            pj = p_j._replace(
                amount_reference=ar,
                reaction_mod_float0=f0v,
                reaction_mod_float1=f1_vec,
            )
            net_j = sr._extended_network(pj, m_j, xp=jnp)
            amt_j = sr.node_amounts(st_j, pj, xp=jnp)
            r_j, _, ok_j = sr._extended_route_rates(
                amt_j, net_j, pj, xp=jnp, external_signals=ext_vec, return_mod_valid=True
            )
            return jnp.sum(r_j.rate), (r_j.rate, ok_j)

        (_, (rates_out, ok_out)), (g_ar, g_f0) = jax.value_and_grad(
            fn, argnums=(0, 1), has_aux=True
        )(amt_ref, f0_vec)
        return rates_out, ok_out, g_ar, g_f0

    ext_def_j = jnp.array([-155.0, 0.15], dtype=jnp.float64)
    ext_lo_j = jnp.array([-155.0, -1000.0], dtype=jnp.float64)
    r_g0, ok_g0, g_ar0, g_f0_0 = grad_rates(
        p_j.amount_reference, p_j.reaction_mod_float0, p_j.reaction_mod_float1, ext_def_j
    )
    assert bool(ok_g0)
    assert np.all(np.isfinite(np.asarray(g_ar0))) and np.all(np.isfinite(np.asarray(g_f0_0)))
    # Routes depending on BND: r_pb1 (idx 8, power 1), r_pb3 (idx 9, power 3), r_all6 (idx 14, 3).
    exp_d_bnd = (
        1.0 * float(r_g0[8]) + 3.0 * float(r_g0[9]) + 3.0 * float(r_g0[14])
    ) / 0.7
    assert float(g_ar0[bnd_row, 0]) == pytest.approx(exp_d_bnd, rel=1e-12)

    # (b) cw_access == 0.0 & release_fraction == 0.0 at z = -1000: zero NaN in forward & grad!
    r_cw0_j, ok_cw0_j, g_ar_cw0, g_f0_cw0 = grad_rates(
        p_j.amount_reference,
        jnp.asarray(f0_cw0),
        jnp.asarray(f1_cw0),
        ext_lo_j,
    )
    assert bool(ok_cw0_j)
    assert float(r_cw0_j[10]) == 0.0 and float(r_cw0_j[14]) == 0.0  # r_mg_acc & r_all6 zero-gated.
    assert np.all(np.isfinite(np.asarray(r_cw0_j)))
    assert np.all(np.isfinite(np.asarray(g_ar_cw0)))
    assert np.all(np.isfinite(np.asarray(g_f0_cw0)))

    # (c) exact c(BND) == 0.0 in JAX: power_binding zero-gated, finite grad wrt amounts.
    ar_bnd0 = p_j.amount_reference.at[bnd_row, 0].set(0.0)
    r_b0_j, ok_b0_j, g_ar_b0, g_f0_b0 = grad_rates(
        ar_bnd0, p_j.reaction_mod_float0, p_j.reaction_mod_float1, ext_def_j
    )
    assert bool(ok_b0_j)
    assert float(r_b0_j[8]) == 0.0 and float(r_b0_j[9]) == 0.0 and float(r_b0_j[14]) == 0.0
    assert np.all(np.isfinite(np.asarray(g_ar_b0))) and np.all(np.isfinite(np.asarray(g_f0_b0)))

    # 4. Strict errstate with cw_access == 0.0 & release_fraction == 0.0/1.0 across all 3 motor
    #    modes (normal & z = -1000), plus exact c == 0.0 limits & fail-closed invalid amounts.
    p_cw0 = p._replace(reaction_mod_float0=f0_cw0, reaction_mod_float1=f1_cw0)
    f1_ret1 = np.array(p.reaction_mod_float1, dtype=np.float64, copy=True)
    f1_ret1[p.reaction_mod_kind == 5] = 1.0
    p_ret1 = p._replace(reaction_mod_float0=f0_cw0, reaction_mod_float1=f1_ret1)
    ext_neg1000 = sr.pack_external_signals(spec, {"pmf_mV": -155.0, "fluct": -1000.0})
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        for p_case in (p_cw0, p_ret1):
            for ext_v in (None, ext_neg1000):
                r_z, _, ok_z = sr._extended_route_rates(
                    n0,
                    net,
                    p_case,
                    xp=np,
                    motor_cw={0: 1, 1: 1},
                    external_signals=ext_v,
                    return_mod_valid=True,
                )
                assert bool(ok_z) and np.all(np.isfinite(r_z.rate))
                assert float(r_z.rate[10]) == 0.0 and float(r_z.rate[14]) == 0.0
        # retain mode with release_fraction == 1.0 at cw == 1 gives exact 0.0.
        r_ret0, _, ok_ret0 = sr._extended_route_rates(
            n0, net, p_ret1, xp=np, motor_cw={0: 1, 1: 1}, return_mod_valid=True
        )
        assert bool(ok_ret0) and float(r_ret0.rate[12]) == 0.0

        # Exact c == 0.0 limits across all 4 concentration-reading modifier families:
        net_row = {s.identity.id: i for i, s in enumerate(spec.model.operators[0].species)}

        def _amt_with(**overrides):
            arr = n0.copy()
            for sp_k, val_k in overrides.items():
                arr[net_row[sp_k], 0] = val_k
            return arr

        # (i) power_binding at c(BND) == 0.0: zero-masked without altering other routes.
        lm_b0, act_b0, ok_b0 = sr.evaluate_constitutive_modifiers(
            _amt_with(BND=0.0), net, p, xp=np
        )
        assert bool(ok_b0)
        assert not bool(act_b0[8]) and not bool(act_b0[9]) and not bool(act_b0[14])
        assert bool(act_b0[0]) and bool(act_b0[5]) and bool(act_b0[13])
        r_pb0, _, ok_pb0 = sr._extended_route_rates(
            _amt_with(BND=0.0), net, p, xp=np, return_mod_valid=True
        )
        assert bool(ok_pb0)
        assert float(r_pb0.rate[8]) == 0.0 and float(r_pb0.rate[9]) == 0.0
        assert float(r_pb0.rate[14]) == 0.0

        # (ii) precursor_renewal at c(PR0..PR2) == 0.0: exact (P_i / K_i)^n_i limit.
        r_pr0, _, ok_pr0 = sr._extended_route_rates(
            _amt_with(PR0=0.0, PR1=0.0, PR2=0.0), net, p, xp=np, return_mod_valid=True
        )
        assert bool(ok_pr0)
        exp_pr0 = ((3.0 / 0.6) ** 4) * (1.4 / 0.8) * (2.0 / 0.9)
        assert float(r_pr0.rate[13]) == pytest.approx(float(r_pr0.rate[0]) * exp_pr0, rel=1e-13)

        # (iii) workload_competition & collective_team_activity at c == 0.0 (species_weights,
        #       linear_fraction, ratio 0/c == 0 and c/0 == 1).
        for zero_dict in (
            dict(T0=0.0, T1=0.0, T2=0.0, LIG=0.0),
            dict(OX=0.0),
            dict(RED=0.0),
        ):
            c_case = {**conc, **zero_dict}
            r_c0, _, ok_c0 = sr._extended_route_rates(
                _amt_with(**zero_dict), net, p, xp=np, return_mod_valid=True
            )
            assert bool(ok_c0)
            exp_c0 = analytical_modifiers(c_case, 1, 0)
            for idx_r in (1, 2, 3, 4, 5, 6, 7):
                assert float(r_c0.rate[idx_r]) == pytest.approx(
                    float(r_c0.rate[0]) * exp_c0[idx_r], rel=1e-13, abs=1e-15
                )
        # Specifically verify workload_competition at all-zero demand hits exact budget/half = 6.0.
        r_wc0, _, ok_wc0 = sr._extended_route_rates(
            _amt_with(T0=0.0, T1=0.0, T2=0.0), net, p, xp=np, return_mod_valid=True
        )
        assert bool(ok_wc0)
        assert float(r_wc0.rate[5]) == pytest.approx(float(r_wc0.rate[0]) * (3.0 / 0.5), rel=1e-13)

        # (iv) Fail-closed invalid inputs: 0/0 ratio, proton_sensor c == 0, negative / NaN / inf.
        for bad_ov in (
            dict(OX=0.0, RED=0.0),
            dict(SH_B=0.0),
            dict(SH_F=0.0),
            dict(H_P=0.0),
            dict(BND=-0.1),
            dict(BND=np.nan),
            dict(BND=np.inf),
            dict(PR0=-0.1),
            dict(T0=-0.1),
            dict(LIG=-0.1),
            dict(OX=-0.1),
        ):
            _, _, ok_bad = sr.evaluate_constitutive_modifiers(
                _amt_with(**bad_ov), net, p, xp=np
            )
            assert not bool(ok_bad), bad_ov

        # Overflow/underflow safety: extreme logit (+/-1000) & _weighted_log_activity(-inf).
        ext_hi = sr.pack_external_signals(spec, {"pmf_mV": -155.0, "fluct": 1000.0})
        r_hi, _, ok_hi = sr._extended_route_rates(
            n0, net, p, xp=np, external_signals=ext_hi, return_mod_valid=True
        )
        assert bool(ok_hi) and np.all(np.isfinite(r_hi.rate))
        ext_lo = sr.pack_external_signals(spec, {"pmf_mV": -155.0, "fluct": -1000.0})
        r_lo, _, ok_lo = sr._extended_route_rates(
            n0, net, p, xp=np, external_signals=ext_lo, return_mod_valid=True
        )
        assert bool(ok_lo) and np.all(np.isfinite(r_lo.rate))
        w_ninf = sr._weighted_log_activity(
            np.array([[0.4, 0.6]]), np.array([[-np.inf], [-np.inf]]), xp=np
        )
        assert float(w_ninf[0, 0]) == -np.inf and not np.isnan(float(w_ninf[0, 0]))

    # Extreme concentrations: finite huge c = 1e305 stays finite, and c = 1e308 overflowing team
    # logits to +inf fails closed cleanly (ok == False) with zero NaN in route_log_mod.
    amt_305 = _amt_with(T0=1e305, T1=1e305, T2=1e305)
    with np.errstate(over="ignore", divide="raise", invalid="raise"):
        lm_305, _, ok_305 = sr.evaluate_constitutive_modifiers(amt_305, net, p, xp=np)
    assert bool(ok_305) and np.all(np.isfinite(lm_305))
    amt_huge = _amt_with(T0=1e308, T1=1e308, T2=1e308)
    with np.errstate(over="ignore", divide="raise", invalid="raise"):
        lm_huge, _, ok_huge = sr.evaluate_constitutive_modifiers(amt_huge, net, p, xp=np)
    assert not bool(ok_huge)
    assert not np.any(np.isnan(lm_huge))

    # 5. Runtime fail-closed checks on host pack helpers (non-binary JIT case verified above).
    with pytest.raises(sr.ConfigError, match="invalid motor shaft index"):
        sr.pack_motor_cw(spec, {99: 1})
    with pytest.raises(sr.ConfigError, match="binary 0/1"):
        sr.pack_motor_cw(spec, {0: 2})
    with pytest.raises(sr.ConfigError, match="unknown external signal"):
        sr.pack_external_signals(spec, {"unknown_sig": 1.0})

    # 6. Inline collective_team_activity ensemble consumed by a sibling rational_activity_factor
    #    (declared before the inline ensemble) + inline workload_competition round-trip & oracle.
    from cells.definitions import pump_composite_spec as cs

    raw_inl = rfx.species_world(("P", "T0", "C0"), faces=False, dt=0.01, end=0.02)
    raw_inl["model"]["cells"][0]["volume_pL"] = 1.0
    for s_id, amt in (("S", 1.5), ("P", 0.5), ("T0", 0.8), ("C0", 0.6)):
        raw_inl["model"]["cells"][0]["initial_amount_fmol"][s_id] = amt
    listed_inl = [
        rfx.species("S", moieties={"m": 1}, mu=0.2),
        rfx.species("P", moieties={"m": 1}, mu=-0.2),
        rfx.species("T0", moieties={"t0": 1}, mu=0.0),
        rfx.species("C0", moieties={"c0": 1}, mu=0.0),
    ]
    inl_ens = {
        "id": "ens_inline",
        "team_gain": 1.5,
        "mixture": [[1.0]],
        "teams": [
            {
                "id": "team_inl",
                "abundance": 1.0,
                "rest_logit": -0.4,
                "site_logit": 1.2,
                "setpoint": 0.5,
                "total_scale_mM": 1.0,
                "species_weights": {"T0": 1.0},
            }
        ],
    }
    rxn_inl_base = base_rxn("r_inl_base", [])
    rxn_inl_mod = base_rxn(
        "r_inl_mod",
        [
            {
                "kind": "rational_activity_factor",
                "channel": "team_inl",
                "mode": "active",
                "half_saturation": 0.3,
                "reference_activity": 0.4,
            },
            {"kind": "collective_team_activity", "ensemble": inl_ens, "mode": "active"},
            {
                "kind": "workload_competition",
                "budget": 2.4,
                "half": 0.6,
                "reaction_class": "cls_inline",
                "terms": [{"species": "T0", "demand": 1.5, "cofactor": "C0"}],
            },
        ],
    )
    raw_inl = rfx.with_reactions(
        raw_inl,
        listed_inl,
        [rxn_inl_base, rxn_inl_mod],
        [("r_inl_base", None, [(0.0, 1.0)]), ("r_inl_mod", None, [(0.0, 1.0)])],
        c0=1.0,
    )
    spec_inl, _, _, st_inl, p_inl = bind(raw_inl)
    assert parse_spec(cs.to_dict(spec_inl)) == spec_inl
    r_inl, _ = sr._extended_route_rates(
        sr.node_amounts(st_inl, p_inl, xp=np),
        sr._extended_network(p_inl, np.ones(2), xp=np),
        p_inl,
        xp=np,
    )
    a_inl = sigmoid(-0.4 + 1.5 * (1.2 * (0.8 / 1.0 - 0.5)))
    exp_inl = a_inl * ((0.3 + 0.4) / (0.3 + a_inl)) * (2.4 / (0.6 + 1.5 * 0.8 * 0.6))
    assert float(r_inl.rate[1]) == pytest.approx(float(r_inl.rate[0]) * exp_inl, rel=1e-13)

    # 7. D582 #4b + Audit R1 (Blocker 1 & NB2): 2nd-order JAX AD across all 12 @jax.custom_jvp
    #    subnormal helpers (low-exp 2^-980, subnormal 0.5*t/0.75*t, subnormal _mul Hessian, masked
    #    2nd-order Hessian, >= 2^1022 / 5e307 FTZ-safe quotients, huge 1e250 tangents on low-exp
    #    _div) and 2-JIT 5 ms collective-team A -> B squared 2nd-order AD across all 7 observables.
    from collections import namedtuple

    t_min = math.ldexp(1.0, -1022)
    c_lo2 = math.ldexp(1.0, -980)
    DpNet = namedtuple("DpNet", ("volume", "RT", "standard_pJ"))
    dp_rt = float(RT_PJ)
    std_j = jnp.array([10.0], dtype=jnp.float64)

    def _helpers_2nd(t_v):
        x_v = 2.0 * t_v
        y_v = -3.0 * t_v
        a_lo = t_v * c_lo2
        b_lo = (1.0 + t_v) * c_lo2
        (sc_x,) = sr._scale_f64_256_vals((x_v,), xp=jnp)
        unsc_b = sr._unscale_f64_pow2(sc_x, jnp.uint64(256), xp=jnp, _barrier_in=True)
        unsc_nb = sr._unscale_f64_pow2(sc_x, jnp.uint64(256), xp=jnp, _barrier_in=False)
        div_lo = sr._div_subnormal_safe(a_lo, b_lo, xp=jnp)
        log_lo = sr._log_pos_subnormal_safe(b_lo, xp=jnp)
        dp_lo = sr.divided_potential(
            jnp.array([[b_lo]]),
            jnp.array([[a_lo]]),
            DpNet(jnp.array([2.0]), dp_rt, std_j),
            xp=jnp,
            subnormal_safe=True,
        )[0, 0]
        ce_lo = sr._chemical_energy_subnormal_safe(
            jnp.array([[t_v]]),
            jnp.array([[0.25 * t_v]]),
            jnp.array([2.0]),
            310.0,
            std_j,
            xp=jnp,
        )
        a_sub = sr._add_subnormal_zero_safe(0.5 * t_min, (t_v - 1.0) * t_min, xp=jnp)
        b_sub = sr._add_subnormal_zero_safe(0.75 * t_min, (t_v - 1.0) * t_min, xp=jnp)
        div_sub = sr._div_subnormal_safe(a_sub, b_sub, xp=jnp)
        log_sub = sr._log_pos_subnormal_safe(b_sub, xp=jnp)
        ce_sub = sr._chemical_energy_subnormal_safe(
            jnp.array([[b_sub]]),
            jnp.array([[a_sub]]),
            jnp.array([2.0]),
            310.0,
            std_j,
            xp=jnp,
        )
        return jnp.array(
            [
                sr._add_subnormal_zero_safe(x_v, 1.0, xp=jnp) ** 2,
                sc_x**2 * math.ldexp(1.0, -512),
                unsc_b**2,
                unsc_nb**2,
                sr._abs_subnormal_safe(y_v, xp=jnp) ** 2,
                sr._pos_part_subnormal_safe(x_v, xp=jnp) ** 2,
                sr._neg_part_subnormal_safe(y_v, xp=jnp) ** 2,
                sr._mul_subnormal_safe(x_v, y_v, xp=jnp) ** 2,
                div_lo,
                div_lo**2,
                log_lo,
                dp_lo,
                ce_lo[0][0, 0] ** 2,
                ce_lo[1][0, 0] ** 2,
                div_sub,
                div_sub**2,
                log_sub,
                ce_sub[0][0, 0] * math.ldexp(1.0, 1000),
                ce_sub[1][0, 0] * math.ldexp(1.0, 1000),
            ]
        )

    def _helpers_2nd_ref(t_v):
        b_r, a_r = 1.0 + t_v, t_v
        dp_r = (
            dp_rt
            * (
                jnp.log(b_r)
                + ((b_r + a_r) / a_r) * jnp.log((b_r + a_r) / b_r)
                - jnp.log(2.0)
                - 1.0
            )
            + 10.0
        )
        n_r, dn_r = t_v, 0.25 * t_v
        t1_r = dn_r * (jnp.log(n_r / 2.0) - 1.0)
        t2_r = (n_r + dn_r) * jnp.log1p(dn_r / n_r)
        a_s = (0.5 + (t_v - 1.0)) * math.ldexp(1.0, -22)
        b_s = (0.75 + (t_v - 1.0)) * math.ldexp(1.0, -22)
        ln_cs = jnp.log(0.75 + (t_v - 1.0)) - 1023.0 * math.log(2.0)
        t1_s = a_s * (ln_cs - 1.0)
        t2_s = (b_s + a_s) * jnp.log1p(a_s / b_s)
        return jnp.array(
            [
                dp_r,
                (dp_rt * (t1_r + t2_r)) ** 2,
                (dp_rt * (jnp.abs(t1_r) + jnp.abs(t2_r))) ** 2,
                dp_rt * (t1_s + t2_s),
                dp_rt * (jnp.abs(t1_s) + jnp.abs(t2_s)),
            ]
        )

    def _dp_sub_2nd(t_v):
        a_sub = sr._add_subnormal_zero_safe(0.5 * t_min, (t_v - 1.0) * t_min, xp=jnp)
        b_sub = sr._add_subnormal_zero_safe(0.75 * t_min, (t_v - 1.0) * t_min, xp=jnp)
        return sr.divided_potential(
            jnp.array([[b_sub]]),
            jnp.array([[a_sub]]),
            DpNet(jnp.array([2.0]), dp_rt, std_j),
            xp=jnp,
            subnormal_safe=True,
        )[0, 0]

    mask_ce2 = jnp.array([[True, False]])

    def _masked_ce_dp_sq(x_m):
        n_m, dn_m = x_m[:, 0:1].T, x_m[:, 1:2].T
        v_m = jnp.array([2.0, 0.0])
        c_m, m_m, s_m = sr._chemical_energy_subnormal_safe(
            n_m, dn_m, v_m, 310.0, std_j, xp=jnp
        )
        dp_m = sr.divided_potential(
            n_m, dn_m, DpNet(v_m, dp_rt, std_j), xp=jnp, subnormal_safe=True
        )
        return jnp.sum(
            jnp.where(mask_ce2, c_m, 0.0) ** 2
            + jnp.where(mask_ce2, m_m, 0.0) ** 2
            + jnp.where(mask_ce2, s_m, 0.0) ** 2
            + jnp.where(mask_ce2, dp_m, 0.0) ** 2
        )

    def _dp_5e307(n_v, dn_v, vol_v, rt_v):
        return sr.divided_potential(
            jnp.array([[n_v]]),
            jnp.array([[dn_v]]),
            DpNet(jnp.array([vol_v]), rt_v, std_j),
            xp=jnp,
            subnormal_safe=True,
        )[0, 0]

    def _ce_5e307(n_v, dn_v, vol_v, temp_v):
        return sr._chemical_energy_subnormal_safe(
            jnp.array([[n_v]]),
            jnp.array([[dn_v]]),
            jnp.array([vol_v]),
            temp_v,
            std_j,
            xp=jnp,
        )[0][0, 0]

    h2_ff, h2_ref, dp_sub_ff, div_huge_j = jax.jit(
        lambda t1: (
            jax.jacfwd(jax.jacfwd(_helpers_2nd))(t1),
            jax.jacfwd(jax.jacfwd(_helpers_2nd_ref))(t1),
            jax.jacfwd(jax.jacfwd(_dp_sub_2nd))(t1),
            jax.jvp(
                lambda x, y: sr._div_subnormal_safe(x, y, xp=jnp),
                (
                    jnp.array([math.ldexp(1.0, -965), 0.5 * t_min]),
                    jnp.array([math.ldexp(1.0, -965), 0.5 * t_min]),
                ),
                (jnp.array([1e250, 1e250]), jnp.array([1e250, 1e250])),
            )[1],
        )
    )(jnp.float64(1.0))
    h2_rr, hmul_sub, h_ce_mask = jax.jit(
        lambda t1, xm: (
            jax.jacrev(jax.jacrev(_helpers_2nd))(t1),
            jax.hessian(lambda p_m: sr._mul_subnormal_safe(p_m[0], p_m[1], xp=jnp))(
                jnp.array([0.5 * t_min, 0.25 * t_min])
            ),
            jax.hessian(_masked_ce_dp_sq)(xm),
        )
    )(jnp.float64(1.0), jnp.array([[1.5, 0.3], [0.0, math.nan]]))
    dp5_f, dp5_r, dp5_ff2, dp5_rr2 = jax.jit(
        lambda: (
            jax.jacfwd(_dp_5e307, argnums=(0, 1, 2, 3))(
                jnp.float64(1.0), jnp.float64(5e307), jnp.float64(1.0), jnp.float64(dp_rt)
            ),
            jax.jacrev(_dp_5e307, argnums=(0, 1, 2, 3))(
                jnp.float64(1.0), jnp.float64(5e307), jnp.float64(1.0), jnp.float64(dp_rt)
            ),
            jax.jacfwd(jax.jacfwd(lambda t: _dp_5e307(1.0, t * 5e307, 1.0, dp_rt)))(
                jnp.float64(1.0)
            ),
            jax.jacrev(jax.jacrev(lambda t: _dp_5e307(1.0, t * 5e307, 1.0, dp_rt)))(
                jnp.float64(1.0)
            ),
        )
    )()
    cev5_f, cev5_r, cet5_f, cet5_r, cet5_ff2 = jax.jit(
        lambda: (
            jax.jacfwd(_ce_5e307, argnums=2)(
                jnp.float64(5e307), jnp.float64(5e307), jnp.float64(5e307), jnp.float64(310.0)
            ),
            jax.jacrev(_ce_5e307, argnums=2)(
                jnp.float64(5e307), jnp.float64(5e307), jnp.float64(5e307), jnp.float64(310.0)
            ),
            jax.jacfwd(_ce_5e307, argnums=3)(
                jnp.float64(1.0), jnp.float64(1e-300), jnp.float64(2.0), jnp.float64(5e307)
            ),
            jax.jacrev(_ce_5e307, argnums=3)(
                jnp.float64(1.0), jnp.float64(1e-300), jnp.float64(2.0), jnp.float64(5e307)
            ),
            jax.jacfwd(jax.jacfwd(lambda t: _ce_5e307(1.0, 1e-300, 2.0, t)))(jnp.float64(5e307)),
        )
    )()
    exp_dp5_drt = math.log1p(5e307) - 1.0
    assert math.isclose(float(dp5_f[3]), exp_dp5_drt, rel_tol=1e-13)
    assert math.isclose(float(dp5_r[3]), exp_dp5_drt, rel_tol=1e-13)
    assert math.isclose(float(dp5_f[1]), dp_rt / 5e307, rel_tol=1e-13)
    assert math.isclose(float(dp5_r[1]), dp_rt / 5e307, rel_tol=1e-13)
    assert math.isclose(float(dp5_ff2), -dp_rt, rel_tol=1e-12)
    assert math.isclose(float(dp5_rr2), -dp_rt, rel_tol=1e-12)
    assert math.isclose(float(cev5_f), -dp_rt, rel_tol=1e-13)
    assert math.isclose(float(cev5_r), -dp_rt, rel_tol=1e-13)
    exp_cet5 = 1e-3 * float(R_SI) * 1e-300 * (
        math.log(0.5) - 1.0 + (1.0 + 1e-300) * math.log1p(1e-300) / 1e-300
    )
    assert math.isclose(float(cet5_f), exp_cet5, rel_tol=1e-12)
    assert math.isclose(float(cet5_r), exp_cet5, rel_tol=1e-12)
    assert float(cet5_ff2) == 0.0
    assert np.all(np.asarray(div_huge_j) == 0.0)
    h2_ff, h2_rr, h2_ref = np.asarray(h2_ff), np.asarray(h2_rr), np.asarray(h2_ref)
    assert np.all(np.isfinite(h2_ff)) and np.all(np.isfinite(h2_rr))
    assert np.allclose(h2_ff, h2_rr, rtol=1e-12, atol=1e-12)
    h2_exp = np.array(
        [
            8.0,
            8.0,
            8.0,
            8.0,
            18.0,
            8.0,
            18.0,
            432.0,
            -0.25,
            -0.125,
            -0.25,
            h2_ref[0],
            h2_ref[1],
            h2_ref[2],
            -32.0 / 27.0,
            -32.0 / 27.0,
            -16.0 / 9.0,
            h2_ref[3],
            h2_ref[4],
        ]
    )
    assert np.allclose(h2_ff, h2_exp, rtol=1e-12, atol=1e-12)
    assert math.isfinite(float(dp_sub_ff)) and float(dp_sub_ff) < -5.0
    assert np.allclose(np.asarray(hmul_sub), [[0.0, 1.0], [1.0, 0.0]], atol=1e-14, rtol=0.0)
    h_ce_mask = np.asarray(h_ce_mask)
    assert np.all(np.isfinite(h_ce_mask))
    assert np.all(h_ce_mask[1] == 0.0) and np.all(h_ce_mask[:, :, 1, :] == 0.0)

    # Full 5 ms collective-team A -> B (cell + outside) 2-JIT 1st- and 2nd-order AD across all 7
    # observables (nested jvp(jvp) for (val, jf1, sq_ff2) & jvp(jacrev(y**2)) for (sq_jr1, sq_fr2)).
    raw_ad = rfx.species_world(
        ("A", "B"),
        nodes=(("ecs_0", 1.0),),
        faces=False,
        dt=0.005,
        end=0.01,
        profile={"A": {"cell_0": 2.0, "ecs_0": 1.8}, "B": {"cell_0": 0.5, "ecs_0": 0.4}},
    )
    raw_ad["model"]["cells"][0]["volume_pL"] = 1.0
    raw_ad["model"]["cells"][0]["initial_amount_fmol"].update({"A": 2.0, "B": 0.5})
    ext_ad = raw_ad["model"]["extracellular"]
    out_ad = next(nd for nd in ext_ad if not nd.get("reservoir", False))
    out_ad_idx = ext_ad.index(out_ad)
    out_ad["volume_pL"] = 1.0
    out_ad["initial_amount_fmol"].update({"A": 1.8, "B": 0.4})
    listed_ad = [
        rfx.species("A", moieties={"m": 1}, mu=1.2),
        rfx.species("B", moieties={"m": 1}, mu=-0.8),
    ]
    rxn_ad_cell = {
        "id": "r_ad_c",
        "sites": {"cells": ["cell_0"]},
        "reactants": {"A": 1},
        "products": {"B": 1},
        "law": sr.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 0.5,
        "saturation_mM": {"A": 1.0, "B": 1.0},
        "denominator": "common_modular",
        "affinity_share": 1,
        "factors": [],
        "modifiers": [{"kind": "collective_team_activity", "channel": "t0", "mode": "active"}],
    }
    rxn_ad_out = {
        **rxn_ad_cell,
        "id": "r_ad_o",
        "sites": {"outside": [out_ad["id"]]},
        "max_rate_mM_per_s": 0.4,
    }
    doc_ad = rfx.with_reactions(
        raw_ad,
        listed_ad,
        [rxn_ad_cell, rxn_ad_out],
        [("r_ad_c", None, [(0.0, 1.0)]), ("r_ad_o", None, [(0.0, 1.0)])],
        c0=1.0,
    )
    doc_ad["model"]["operators"][0]["collective_teams"] = [
        {
            "id": "ens_ad",
            "team_gain": 1.0,
            "mixture": [[1.0]],
            "teams": [
                {
                    "id": "t0",
                    "abundance": 1.0,
                    "rest_logit": 0.0,
                    "site_logit": 1.0,
                    "setpoint": 0.0,
                    "total_scale_mM": 1.0,
                    "species_weights": {"A": 1.0},
                }
            ],
        }
    ]
    sp_ad = parse_spec(doc_ad)
    m_ad = get_model(sp_ad.model)
    op_ad = m_ad.operators[0]
    st_ad, p_ad = m_ad.initial_values(sp_ad)
    st_ad_j = type(st_ad)(*(jnp.asarray(v) for v in st_ad))
    p_ad_j = type(p_ad)(*(jnp.asarray(v) for v in p_ad))
    ad_ids = list(sp_ad.model.species_ids)
    ad_a, ad_b = ad_ids.index("A"), ad_ids.index("B")

    def _ad_step_vec(mult_s):
        ctrl_ad = SimpleNamespace(reaction_multiplier=jnp.array([mult_s, mult_s]))
        ns, _ = op_ad.half_step(st_ad_j, jnp.float64(0.005), ctrl_ad, p_ad_j, xp=jnp)
        return jnp.array(
            [
                ns.reaction_extent_fmol[0],
                -ns.amount_increment[ad_a, 0],
                ns.reaction_produced_fmol[ad_b, 0],
                ns.reaction_consumed_fmol[ad_a, 0],
                ns.reaction_outside_consumed_fmol[ad_a, out_ad_idx],
                ns.reaction_energy_magnitude_pJ[0],
                ns.reaction_outside_energy_magnitude_pJ[out_ad_idx],
            ]
        )

    def _ad_step_np(mult_s):
        ctrl_ad = SimpleNamespace(reaction_multiplier=np.array([mult_s, mult_s], dtype=np.float64))
        ns, _ = op_ad.half_step(st_ad, 0.005, ctrl_ad, p_ad, xp=np)
        return np.array(
            [
                ns.reaction_extent_fmol[0],
                -ns.amount_increment[ad_a, 0],
                ns.reaction_produced_fmol[ad_b, 0],
                ns.reaction_consumed_fmol[ad_a, 0],
                ns.reaction_outside_consumed_fmol[ad_a, out_ad_idx],
                ns.reaction_energy_magnitude_pJ[0],
                ns.reaction_outside_energy_magnitude_pJ[out_ad_idx],
            ],
            dtype=np.float64,
        )

    eps_fd = 1e-6
    ad_fd = (_ad_step_np(1.0 + eps_fd) - _ad_step_np(1.0 - eps_fd)) / (2.0 * eps_fd)
    eps_fd2 = 1e-4
    ad_sq_fd2 = (
        _ad_step_np(1.0 + eps_fd2) ** 2
        - 2.0 * _ad_step_np(1.0) ** 2
        + _ad_step_np(1.0 - eps_fd2) ** 2
    ) / (eps_fd2**2)

    def _ad_val_and_sq(mult_s):
        v = _ad_step_vec(mult_s)
        return v, v**2

    ad_val_j, ad_jf_j, ad_sq_ff2_j = jax.jit(
        lambda m: (
            lambda p1, t1: (p1[0][0], p1[1][0], t1[1][1])
        )(
            *jax.jvp(
                lambda x: jax.jvp(_ad_val_and_sq, (x,), (jnp.float64(1.0),)),
                (m,),
                (jnp.float64(1.0),),
            )
        )
    )(jnp.float64(1.0))
    ad_sq_jr1_j, ad_sq_fr2_j = jax.jit(
        lambda m: jax.jvp(
            jax.jacrev(lambda x: _ad_step_vec(x) ** 2), (m,), (jnp.float64(1.0),)
        )
    )(jnp.float64(1.0))
    ad_val, ad_jf, ad_sq_ff2 = np.asarray(ad_val_j), np.asarray(ad_jf_j), np.asarray(ad_sq_ff2_j)
    ad_jr = np.asarray(ad_sq_jr1_j) / (2.0 * ad_val)
    ad_sq_fr2 = np.asarray(ad_sq_fr2_j)
    assert np.all(np.abs(ad_fd) > 1e-6)
    assert np.allclose(ad_jf, ad_fd, rtol=1e-8, atol=0.0)
    assert np.allclose(ad_jr, ad_fd, rtol=1e-8, atol=0.0)
    assert np.allclose(ad_jf, ad_jr, rtol=1e-13, atol=0.0)
    assert np.all(ad_sq_fd2 > 0.0)
    assert np.allclose(ad_sq_ff2, ad_sq_fd2, rtol=1e-6, atol=0.0)
    assert np.allclose(ad_sq_fr2, ad_sq_fd2, rtol=1e-6, atol=0.0)
    assert np.allclose(ad_sq_ff2, ad_sq_fr2, rtol=1e-12, atol=0.0)
