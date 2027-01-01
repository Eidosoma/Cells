"""Compiled JAX reverse-mode AD, jacrev/jvp sensitivity parity, and tied-maximum JVP
tests split from test_rapid_binding_kernel.py."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from cells.laws.reactions import rapid_binding as kernel
from tests.unit.test_rapid_binding_kernel import masks


def test_rapid_binding_compiled_reverse_mode_jvp_and_tied_max_ad_jax():
    """Compiled jax.grad/jacfwd parity, 2-ligand jacrev/jvp sensitivity, and tied max."""
    # D595 Finding #2: reverse-mode jax.grad through free_ligands matches jacfwd (no 0/TINY NaN).
    c_ad = jnp.array([[[0.0], [1.0], [2.0]]])
    lb_ad = jnp.array([[0.0, 10.0, 0.0]])
    pr_ad = jnp.ones((1, 3), dtype=bool)
    h_ad = jnp.ones((1, 1), dtype=bool)
    cl_ad = jnp.ones((1, 1, 1))
    cb_ad = jnp.ones((1, 1, 1))
    tb_ad = jnp.ones((1, 1))

    @jax.jit
    def grad_pair(t_val):
        def solve_u(tv):
            return kernel.free_ligands(
                jnp.array([[tv]]), tb_ad, lb_ad, c_ad, pr_ad, h_ad, cl_ad, cb_ad, xp=jnp
            )[0][0, 0]

        return jax.jacfwd(solve_u)(t_val), jax.grad(solve_u)(t_val)

    for t_ad in (0.5, 1.0, 2.0):
        gf_ad, gr_ad = (float(x) for x in grad_pair(jnp.array(t_ad)))
        assert math.isfinite(gr_ad) and abs(gr_ad - gf_ad) <= 1e-11 * abs(gf_ad)

    f80 = (("B", (), 0.0), ("BX", (("X", 1),), 80.0), ("BY", (("Y", 1),), 80.0))
    net80 = kernel.network(("X", "Y"), (("B", f80, 1.0, (("X", 1.0), ("Y", 1.0))),))
    j2_c, j2_p = jnp.asarray(net80["counts"]), jnp.asarray(net80["present"])
    h80_1n, cl80_1n, cb80_1n = masks(net80, 1)
    h80_1j, cl80_1j, cb80_1j = (jnp.asarray(a) for a in (h80_1n, cl80_1n, cb80_1n))

    def _f2_ad(tl_v, tb_v, lb_v):
        return kernel.free_ligands(
            tl_v[:, None], tb_v[:, None], lb_v, j2_c, j2_p, h80_1j, cl80_1j, cb80_1j, xp=jnp
        )[0][:, 0]

    ad2_rev = jax.jit(jax.jacrev(_f2_ad, argnums=0))
    ad2_jvp = jax.jit(
        lambda tl_v, tv, lb_v: jax.jvp(lambda x: _f2_ad(x, jnp.array([1.0]), lb_v), (tl_v,), (tv,))[
            1
        ]
    )
    for lw_ad in ((0.0, 0.0), (12.0, 12.0), (80.0, 80.0)):
        lb_ad_np = np.array([[0.0, lw_ad[0], lw_ad[1]]])
        ar_np = np.asarray(ad2_rev(jnp.array([0.5, 0.5]), jnp.array([1.0]), jnp.asarray(lb_ad_np)))
        u_ad, ok_ad = kernel.free_ligands(
            np.array([[0.5], [0.5]]),
            np.ones((1, 1)),
            lb_ad_np,
            net80["counts"],
            net80["present"],
            h80_1n,
            cl80_1n,
            cb80_1n,
            xp=np,
        )
        assert ok_ad.all()
        _, forms_ad = kernel.speciation(
            u_ad, np.ones((1, 1)), lb_ad_np, net80["counts"], net80["present"], xp=np
        )
        sens_ad, _ = kernel.free_log_sensitivity_block(
            u_ad,
            forms_ad[:, 0],
            lb_ad_np,
            net80["counts"],
            net80["present"],
            h80_1n,
            np.ones((1, 1), dtype=bool),
            np.array([1.0]),
            np.arange(3),
            3,
            xp=np,
        )
        assert np.all(np.isfinite(ar_np))
        assert np.allclose(ar_np, sens_ad[:2, :2, 0], rtol=1e-12, atol=0.0)
        assert abs(float(ar_np[0, 1] - ar_np[1, 0])) <= 1e-12 * max(abs(float(ar_np[0, 1])), 1.0)
    # Round-2 audit B1: tied-maximum JVP in _log_probs_basic and free_ligands along [1, -1].
    t_mask = jnp.ones((1, 3), dtype=bool)
    a_tie = jnp.array([[0.0, 5.0, 5.0]])
    _, p_tie, _ = kernel._log_probs_basic(a_tie, t_mask, xp=jnp)
    jp_tie = np.asarray(jax.jacfwd(lambda x: kernel._log_probs_basic(x, t_mask, xp=jnp)[1])(a_tie))
    jl_tie = np.asarray(jax.grad(lambda x: kernel._log_probs_basic(x, t_mask, xp=jnp)[2][0])(a_tie))
    assert np.allclose(jp_tie.sum(axis=(0, 1)), 0.0, atol=1e-15)
    assert np.allclose(jl_tie, np.asarray(p_tie), rtol=0, atol=1e-15)
    jvp_80 = np.asarray(
        ad2_jvp(jnp.array([0.5, 0.5]), jnp.array([1.0, -1.0]), jnp.array([[0.0, 80.0, 80.0]]))
    )
    assert np.allclose(jvp_80, np.array([2.0, -2.0]), rtol=1e-12, atol=0.0)
