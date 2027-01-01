"""Compiled JAX S6, 1-ligand boundary/span/multi-phase solves, SPD Hessian, and score
contrast tests split from test_rapid_binding_kernel.py."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from cells.laws.reactions import rapid_binding as kernel
from cells.laws.reactions import rapid_proton_buffer as b4
from tests.unit.test_rapid_binding_kernel import (
    binder_spec,
    masks,
    one_step_k,
    solve,
    system,
    totals,
)


def test_rapid_binding_compiled_s6_1lig_hessian_and_contrast_jax():
    """Compiled S6, 1-ligand padded solves, SPD Hessian, and score contrast parity."""
    ligands, binders, volume, net, tl, tb, held, u, valid = solve("S6")
    _, comp_l, comp_b = masks(net, tl.shape[1])
    arrays = [
        jnp.asarray(a)
        for a in (net["log_beta"], net["counts"], net["present"], held, comp_l, comp_b)
    ]

    @jax.jit
    def run(tl, tb):
        return kernel.free_ligands(tl, tb, *arrays, xp=jnp)

    u_dev, valid_dev = run(jnp.asarray(tl), jnp.asarray(tb))
    assert np.asarray(valid_dev).all()
    assert np.allclose(np.asarray(u_dev), u, rtol=0, atol=1e-12)

    # D584 + D593: single shared compiled (L=1, B=3, F=65, N=3) JAX callable across signed
    # boundary permutations, positive trace H (S1), and the 65-form span-guarded binder.
    def pad_1lig(tl_a, tb_a, net_a, h_a, cl_a, cb_a, *, b_max=3, f_max=65, n_max=3):
        nb_a, nf_a = net_a["present"].shape
        n_a = tl_a.shape[1]
        tl_p = np.ones((1, n_max))
        tl_p[:, :n_a] = tl_a
        tb_p = np.zeros((b_max, n_max))
        tb_p[:nb_a, :n_a] = tb_a
        lb_p = np.zeros((b_max, f_max))
        lb_p[:nb_a, :nf_a] = net_a["log_beta"]
        cnt_p = np.zeros((b_max, f_max, 1))
        cnt_p[:nb_a, :nf_a, :] = net_a["counts"]
        pre_p = np.zeros((b_max, f_max), dtype=bool)
        pre_p[:, 0] = True
        pre_p[:nb_a, :nf_a] = net_a["present"]
        h_p = np.zeros((1, n_max), dtype=bool)
        h_p[:, :n_a] = h_a
        cl_p = np.zeros((1, 1, n_max))
        cl_p[:, :, :n_a] = cl_a
        cb_p = np.zeros((1, b_max, n_max))
        cb_p[:, :nb_a, :n_a] = cb_a
        return [
            jnp.asarray(x)
            for x in (tl_p, tb_p, lb_p, cnt_p, pre_p, h_p, cl_p, cb_p, net_a["margin_vertices"])
        ]

    @jax.jit
    def run_1lig(tl_a, tb_a, lb_a, cnt_a, pres_a, h_a, cl_a, cb_a, v_a):
        return kernel.free_ligands(
            tl_a, tb_a, lb_a, cnt_a, pres_a, h_a, cl_a, cb_a, vertices=v_a, xp=jnp
        )

    rel_specs = tuple((f"rel1_{k}",) + binder_spec("rel1", ("H",))[1:] for k in range(3))
    rnet = kernel.network(("H",), rel_specs)
    r_held, r_cl, r_cb = masks(rnet, 3)
    r_tl = np.array([[-1.7, math.nextafter(-1.7, math.inf), math.nextafter(-1.7, -math.inf)]])
    r_tb = np.array([[0.5, 0.6, 0.6], [0.6, 0.5, 0.6], [0.6, 0.6, 0.5]])
    u_r_dev, ok_r_dev = run_1lig(*pad_1lig(r_tl, r_tb, rnet, r_held, r_cl, r_cb))
    assert np.asarray(ok_r_dev).tolist() == [False, True, False]
    k_rel = math.exp(float(rnet["log_beta"][0, 1]))
    m_pos = 2.0**-52
    h_pos = float(r_tl[0, 1])
    root_pos = (
        2.0
        * k_rel
        * m_pos
        / (k_rel - h_pos + math.hypot(k_rel - h_pos, 2.0 * math.sqrt(k_rel * m_pos)))
    )
    assert abs(math.exp(float(u_r_dev[0, 1])) / root_pos - 1.0) <= 1e-12
    _, s1_b, _, s1_net = system("S1")
    _, s1_tb = totals("S1", ("H",), s1_b)
    s1_held, s1_cl, s1_cb = masks(s1_net, 1)
    s1_tl = np.array([[2.0**-52]])
    u_s1_dev, ok_s1_dev = run_1lig(*pad_1lig(s1_tl, s1_tb[:, :1], s1_net, s1_held, s1_cl, s1_cb))
    h_s1_ref, _ = b4.free_proton(s1_tl[0], s1_tb[:, :1], one_step_k(s1_b, "H")[:, None], xp=np)
    assert bool(ok_s1_dev[0])
    assert abs(math.exp(float(u_s1_dev[0, 0])) / float(h_s1_ref[0]) - 1.0) <= 1e-12

    beta65 = (0.0,) + (-8.0,) * 63 + (6.5,)
    f65 = (("B", (), 0.0),) + tuple((f"HB{i}", (("H", i),), beta65[i]) for i in range(1, 65))
    net65 = kernel.network(("H",), (("B", f65, 1.0, (("H", 1e7),)),))
    h65, cl65, cb65 = masks(net65, 3)
    u65_d, ok65_d = run_1lig(
        *pad_1lig(
            np.ones((1, 3)), np.array([[1 / 1024, 3 / 1024, 5 / 1024]]), net65, h65, cl65, cb65
        )
    )
    assert np.asarray(ok65_d).all()
    assert abs(math.exp(float(u65_d[0, 1])) / 0.9041023217286553 - 1.0) <= 1e-12

    # D602 Track C compiled parity: multi-phase B/BH/BH2 (0, 150, 250) reusing run_1lig.
    f_bh2 = (("B", (), 0.0), ("BH", (("H", 1),), 150.0), ("BH2", (("H", 2),), 250.0))
    net_bh2 = kernel.network(("H",), (("B", f_bh2, 1.0, (("H", 1.0),)),))
    h_bh2, cl_bh2, cb_bh2 = masks(net_bh2, 1)
    u_bh2_d, ok_bh2_d = run_1lig(
        *pad_1lig(np.array([[1.0]]), np.array([[1.0]]), net_bh2, h_bh2, cl_bh2, cb_bh2)
    )
    assert bool(ok_bh2_d[0]) and abs(float(u_bh2_d[0, 0]) - (-125.0)) <= 1e-13

    lig3 = ("X", "Y", "Z")
    # D591 Bug 2 compiled JAX SPD Hessian at u = (-36, -37).
    f2_psd = (("base", (), 0.0), ("rx", (("X", -1),), 0.0), ("ry", (("Y", -1),), 0.0))
    net_psd = kernel.network(("X", "Y"), (("b", f2_psd, 1.0, (("X", 1.0), ("Y", 1.0))),))
    h_psd_d = np.asarray(
        jax.jit(
            lambda uu: kernel._hessian(
                uu,
                jnp.ones((1, 1)),
                jnp.asarray(net_psd["log_beta"]),
                jnp.asarray(net_psd["counts"]),
                jnp.asarray(net_psd["present"]),
                jnp.ones((2, 1), dtype=bool),
                xp=jnp,
            )
        )(jnp.array([[-36.0], [-37.0]]))
    )[:, :, 0]
    v_psd = np.array([1.0, 1.0])
    assert np.all(np.linalg.eigvalsh(h_psd_d) > 0.0)
    assert abs(float(v_psd @ h_psd_d @ v_psd) / 3.796643e-16 - 1.0) < 0.25

    # D593 compiled JAX parity: (7, 9, 11) score contrast (_hessian + jax.jacfwd(residual)).
    f_con = (
        ("base", (), 0.0),
        ("rx", (("X", -7),), 0.0),
        ("ry", (("Y", -9),), 0.0),
        ("rz", (("Z", -11),), 0.0),
    )
    net_con = kernel.network(lig3, (("c", f_con, 1.0, tuple((s, 1.0) for s in lig3)),))
    u_con = jnp.array([[-41.0, -41.0], [-62.0, -62.0], [-50.0 - 2.0**-47, -50.0 - 2.0 * 2.0**-47]])
    j_lb_c = jnp.asarray(net_con["log_beta"])
    j_cnt_c = jnp.asarray(net_con["counts"])
    j_pre_c = jnp.asarray(net_con["present"])
    j_tb_c = jnp.ones((1, 2))
    j_h_c = jnp.ones((3, 2), dtype=bool)

    @jax.jit
    def contrast_pair(uu):
        hess_c = kernel._hessian(uu, j_tb_c, j_lb_c, j_cnt_c, j_pre_c, j_h_c, xp=jnp)
        jac_c = jax.vmap(
            jax.jacfwd(
                lambda uc: kernel.residual(
                    uc[:, None],
                    jnp.zeros((3, 1)),
                    jnp.ones((1, 1)),
                    j_lb_c,
                    j_cnt_c,
                    j_pre_c,
                    jnp.ones((3, 1), dtype=bool),
                    xp=jnp,
                )[0][:, 0]
            ),
            in_axes=1,
        )(uu)
        return hess_c, jnp.moveaxis(jac_c, 0, -1)

    h_con_d, jac_con_d = (np.asarray(x) for x in contrast_pair(u_con))
    for mat_c in (h_con_d, jac_con_d):
        for col, step_i in enumerate((1, 2)):
            p_z = math.exp(-8.0 + 11.0 * step_i * 2.0**-47)
            ref_yz = -99.0 * p_z / (1.0 + p_z) ** 2
            for i, j in ((1, 2), (2, 1)):
                assert abs(float(mat_c[i, j, col]) - ref_yz) <= 2.0**-45 * abs(ref_yz)
        assert mat_c[1, 2, 0] != mat_c[1, 2, 1]
