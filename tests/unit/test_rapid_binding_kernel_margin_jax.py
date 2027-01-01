"""Compiled JAX 3-ligand margin/strong-pool, congruence sensitivity, _safe_total_b,
and jaxpr optimization-barrier tests split from test_rapid_binding_kernel.py."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from cells.laws.reactions import rapid_binding as kernel
from tests.unit.test_rapid_binding_kernel import masks, solve


def test_rapid_binding_compiled_3lig_margin_sensitivity_and_barriers_jax():
    """Compiled 3-ligand margin & strong-pool solves, congruence sensitivity, and jaxpr."""
    # D586 + D591: single shared compiled (L=3, B=1, F=4, V=7, N=4) JAX callable across
    # denom=3 (1/3,1/3,1/3) and denom in {239, 256, 257, 271} + NB1 fori_loop hoisting.
    lig3 = ("X", "Y", "Z")
    f3 = (("base", (), 0.0),) + tuple((f"rel{i}", ((s, -1),), 0.0) for i, s in enumerate(lig3))
    net3 = kernel.network(lig3, (("choice", f3, 1.0, tuple((s, 1.0) for s in lig3)),))
    tl3 = np.array(
        [
            [-1 / 16, -1 / 16, -1 / 16, -7 / 16],
            [-1 / 16, -1 / 16, -1 / 16, -7 / 16],
            [
                math.nextafter(-7 / 8, -math.inf),
                -7 / 8,
                math.nextafter(-7 / 8, math.inf),
                math.nextafter(-1 / 8, math.inf),
            ],
        ]
    )
    tb3 = np.ones((1, 4))
    h3, cl3, cb3 = masks(net3, 4)

    @jax.jit
    def run_3lig(tl_a, tb_a, lb_a, cnt_a, pres_a, h_a, cl_a, cb_a, v_a):
        return (
            kernel.joint_margin(tl_a, tb_a, cnt_a, pres_a, v_a, h_a, xp=jnp),
            *kernel.free_ligands(
                tl_a, tb_a, lb_a, cnt_a, pres_a, h_a, cl_a, cb_a, vertices=v_a, xp=jnp
            ),
        )

    j3_args = [
        jnp.asarray(a) for a in (net3["log_beta"], net3["counts"], net3["present"], h3, cl3, cb3)
    ]
    j3_v = jnp.asarray(net3["margin_vertices"])
    m3_dev, u3_dev, ok3_dev = run_3lig(jnp.asarray(tl3), jnp.asarray(tb3), *j3_args, j3_v)
    m3_np = np.asarray(m3_dev)
    assert m3_np[0] < 0.0 and m3_np[1] == 0.0 and m3_np[2] > 0.0 and m3_np[3] > 0.0
    with np.errstate(all="ignore"):
        u3_host, ok3_host = kernel.free_ligands(
            tl3, tb3, net3["log_beta"], net3["counts"], net3["present"],
            h3, cl3, cb3, vertices=net3["margin_vertices"], xp=np,
        )  # fmt: skip
    assert np.asarray(ok3_dev).tolist() == [False, False, True, True]
    assert ok3_host.tolist() == [False, False, True, True]
    assert np.allclose(np.asarray(u3_dev)[:, 2:], u3_host[:, 2:], rtol=0, atol=1e-13)

    for rel_counts, exp_pos_valid in (
        ((7, 9, 11), True),  # denom 239
        ((1, 18, 26), False),  # denom 256 (below binary64 subnormal)
        ((7, 10, 11), True),  # denom 257
        ((7, 9, 13), True),  # denom 271
    ):
        a_c, b_c, c_c = rel_counts
        f_r = (("base", (), 0.0),) + tuple(
            (f"rel{s}", ((s, -k_c),), 0.0) for s, k_c in zip(lig3, rel_counts, strict=True)
        )
        net_r = kernel.network(lig3, (("choice", f_r, 1.0, tuple((s, 1.0) for s in lig3)),))
        edge = -c_c / 2.0
        tl_r = np.array(
            [
                [-a_c / 4.0, -a_c / 4.0, -a_c / 4.0, -a_c / 4.0],
                [-b_c / 4.0, -b_c / 4.0, -b_c / 4.0, -b_c / 4.0],
                [
                    math.nextafter(edge, -math.inf),
                    edge,
                    math.nextafter(edge, math.inf),
                    math.nextafter(edge, math.inf),
                ],
            ]
        )
        mr_d, ur_d, okr_d = run_3lig(
            jnp.asarray(tl_r),
            jnp.asarray(tb3),
            jnp.asarray(net_r["log_beta"]),
            jnp.asarray(net_r["counts"]),
            jnp.asarray(net_r["present"]),
            j3_args[3],
            j3_args[4],
            j3_args[5],
            jnp.asarray(net_r["margin_vertices"]),
        )
        mr_np = np.asarray(mr_d)
        assert mr_np[0] < 0.0 and mr_np[1] == 0.0 and mr_np[2] > 0.0, rel_counts
        assert np.asarray(okr_d)[:3].tolist() == [False, False, exp_pos_valid], rel_counts
        if exp_pos_valid:
            xr = np.exp(np.asarray(ur_d)[:, 2])
            room_r = (tl_r[2, 2] - edge) / c_c
            assert abs(sum(float(xr[j]) / rel_counts[j] for j in range(3)) / room_r - 1.0) <= 1e-11

    f80 = (("B", (), 0.0), ("BX", (("X", 1),), 80.0), ("BY", (("Y", 1),), 80.0))
    net80 = kernel.network(("X", "Y"), (("B", f80, 1.0, (("X", 1.0), ("Y", 1.0))),))
    # Reuse already-compiled run_3lig (L=3, B=1, F=4, V=7, N=4) with ligand 2 unheld for all 4
    # strong binding_free_pool cases, lw=600, decoupled (80, 0), and mixed batch (0 extra compiles).
    h80_3, cl80_3, cb80_3 = masks(net80, 3)
    cnt23 = np.zeros((1, 4, 3))
    cnt23[:, :3, :2] = net80["counts"]
    pre23 = np.zeros((1, 4), dtype=bool)
    pre23[:, :3] = net80["present"]
    h23 = np.zeros((3, 4), dtype=bool)
    h23[:2, :3] = h80_3
    cl23 = np.zeros((3, 3, 4))
    cl23[:2, :2, :3] = cl80_3
    cb23 = np.zeros((3, 1, 4))
    cb23[:2, :, :3] = cb80_3
    v23 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] * 3 + [[1.0, 0.0, 0.0]])
    j23_s = [jnp.asarray(a) for a in (cnt23, pre23, h23, cl23, cb23, v23)]

    for tl_2, tb_2, lw_2, exp_ok_2 in (
        (
            np.array([[0.5, math.nextafter(0.5, 0.0), math.nextafter(0.5, 1.0)], [0.5, 0.5, 0.5]]),
            np.ones((1, 3)),
            (80.0, 80.0),
            [True, True, True],
        ),
        (
            np.array([[0.25, 2.0, 0.5], [0.75, 2.0, 0.5]]),
            np.array([[1.0, 1.0, -1.0]]),
            (79.0, 80.0),
            [True, True, False],
        ),
        (
            np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]),
            np.ones((1, 3)),
            (600.0, 600.0),
            [True, True, True],
        ),
        (
            np.array([[1.0, 0.5, 0.5], [0.5, 0.5, 0.5]]),
            np.ones((1, 3)),
            (80.0, 0.0),
            [True, True, True],
        ),
    ):
        lb_2 = np.array([[0.0, lw_2[0], lw_2[1]]])
        u2_h, ok2_h = kernel.free_ligands(
            tl_2,
            tb_2,
            lb_2,
            net80["counts"],
            net80["present"],
            h80_3,
            cl80_3,
            cb80_3,
            vertices=net80["margin_vertices"],
            xp=np,
        )
        tl23 = np.ones((3, 4))
        tl23[:2, :3] = tl_2
        tb23 = np.zeros((1, 4))
        tb23[:, :3] = tb_2
        lb23 = np.zeros((1, 4))
        lb23[:, :3] = lb_2
        _, u2_j, ok2_j = run_3lig(jnp.asarray(tl23), jnp.asarray(tb23), jnp.asarray(lb23), *j23_s)
        assert ok2_h.tolist() == exp_ok_2 and np.asarray(ok2_j)[:3].tolist() == exp_ok_2
        for col_i, good_i in enumerate(exp_ok_2):
            if good_i:
                assert np.allclose(np.asarray(u2_j)[:2, col_i], u2_h[:, col_i], rtol=0, atol=1e-13)

    # D595 Finding #4 compiled JAX congruence sensitivity (including XLA subnormal base_free).
    @jax.jit
    def sens2_j(u_a, bf_a, lb_a, c_a):
        return kernel.free_log_sensitivity_block(
            u_a,
            bf_a,
            lb_a,
            c_a,
            jnp.ones((1, 3), dtype=bool),
            jnp.ones((2, 1), dtype=bool),
            jnp.ones((1, 1), dtype=bool),
            jnp.array([1.0]),
            jnp.arange(3),
            3,
            xp=jnp,
        )[0]

    bf_r2 = 1.0 / (1.0 + math.exp(44.12) + math.exp(45.12))
    d_r2_j = np.asarray(
        sens2_j(
            jnp.array([[-44.12], [-45.12]]),
            jnp.array([[bf_r2]]),
            jnp.zeros((1, 3)),
            jnp.array([[[0.0, 0.0], [-1.0, 0.0], [0.0, -1.0]]]),
        )
    )
    h_r2_null = math.exp(-44.12) + math.exp(-45.12) + bf_r2 * (1.0 - bf_r2)
    assert abs(float(d_r2_j[0, 0, 0]) * h_r2_null - 1.0) <= 1e-12
    bf_p2 = 1.0 / (1.0 + 2.0 * math.exp(50.0))
    d_p2_j = np.asarray(
        sens2_j(
            jnp.array([[-50.0], [-50.0]]),
            jnp.array([[bf_p2]]),
            jnp.array([[0.0, 100.0, 100.0]]),
            jnp.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]),
        )
    )
    h_p2_null = 2.0 * math.exp(-50.0) + bf_p2 * (1.0 - bf_p2)
    assert abs(float(d_p2_j[0, 0, 0]) * h_p2_null - 1.0) <= 1e-12
    c_26_j = jnp.asarray(np.vstack((np.zeros(3), -np.diag((1.0, 18.0, 26.0))))[None])
    u_740_j = jnp.array([[-740.0 / k_i] for k_i in (1, 18, 26)])
    d_740_j = np.asarray(
        jax.jit(
            lambda uu, bf: kernel.free_log_sensitivity_block(
                uu,
                bf,
                jnp.zeros((1, 4)),
                c_26_j,
                jnp.ones((1, 4), dtype=bool),
                jnp.ones((3, 1), dtype=bool),
                jnp.ones((1, 1), dtype=bool),
                jnp.array([1.0]),
                jnp.arange(4),
                4,
                xp=jnp,
            )[0]
        )(u_740_j, jnp.array([[math.exp(-740.0) / 3.0]]))
    )
    ref_740 = 1.0 / (math.exp(-740.0 / 18.0) / 324.0 + math.exp(-740.0 / 26.0) / 676.0)
    assert np.all(np.isfinite(d_740_j))
    assert abs(float(d_740_j[0, 0, 0]) / ref_740 - 1.0) <= 1e-12

    # Round-2 audit B1/NB1: _safe_total_b rejects negatives/zeros/inf/nan identically on NumPy
    # and JAX, and jacrev through _spd_solve_checked stays finite on a zero-diagonal Hessian.
    bad_bf = np.array([[-1.0, -5e-324, -0.0, 0.0, math.inf, -math.inf, math.nan]])
    bad_mem = np.ones_like(bad_bf, dtype=bool)
    safe_tb_j = jax.jit(lambda bf, lp: kernel._safe_total_b(bf, lp, jnp.asarray(bad_mem), xp=jnp))
    for lp_val in (0.0, 740.0):
        lp_arr = np.full_like(bad_bf, lp_val)
        got_np = kernel._safe_total_b(bad_bf, lp_arr, bad_mem, xp=np)
        got_jx = np.asarray(safe_tb_j(jnp.asarray(bad_bf), jnp.asarray(lp_arr)))
        assert np.array_equal(got_np, np.zeros_like(bad_bf)) and np.array_equal(got_jx, got_np)
    u_800_j = jnp.array([[-800.0 / k_i] for k_i in (1, 18, 26)])
    jr_800 = np.asarray(
        jax.jit(
            jax.jacrev(
                lambda uu: kernel.free_log_sensitivity_block(
                    uu,
                    jnp.zeros((1, 1)),
                    jnp.zeros((1, 4)),
                    c_26_j,
                    jnp.ones((1, 4), dtype=bool),
                    jnp.ones((3, 1), dtype=bool),
                    jnp.ones((1, 1), dtype=bool),
                    jnp.array([1.0]),
                    jnp.arange(4),
                    4,
                    xp=jnp,
                )[0]
            )
        )(u_800_j)
    )
    assert np.all(np.isfinite(jr_800))

    _, _, _, net, tl, tb, held, _, _ = solve("S6")
    _, comp_l, comp_b = masks(net, tl.shape[1])
    arrays = [
        jnp.asarray(a)
        for a in (net["log_beta"], net["counts"], net["present"], held, comp_l, comp_b)
    ]

    # NB1 + D602: optimization_barriers stay outside all loops; Veltkamp stays outside Newton loops.
    def barrier_counts(jaxpr, in_loop=False, in_newton=False):
        in_l, out_l, velt_l = 0, 0, 0
        for eqn in jaxpr.eqns:
            prim = eqn.primitive.name
            if prim == "optimization_barrier":
                if in_loop:
                    in_l += 1
                else:
                    out_l += 1
            elif in_newton and prim == "mul":
                for iv in eqn.invars:
                    if hasattr(iv, "val") and float(iv.val) == kernel._VELTKAMP_SPLIT:
                        velt_l += 1
            is_loop = prim in ("scan", "while")
            is_newt = is_loop and eqn.params.get("length", 99) > 2
            for val in eqn.params.values():
                subs = (
                    [val.jaxpr]
                    if hasattr(val, "jaxpr")
                    else [item.jaxpr for item in val if hasattr(item, "jaxpr")]
                    if isinstance(val, (tuple, list))
                    else []
                )
                for sub in subs:
                    a, b, c = barrier_counts(sub, in_loop or is_loop, in_newton or is_newt)
                    in_l += a
                    out_l += b
                    velt_l += c
        return in_l, out_l, velt_l

    j_s6_v = jnp.asarray(net["margin_vertices"])
    for fn_trace, x_in, b_in in (
        (
            lambda a, b: kernel.free_ligands(a, b, *arrays, vertices=j_s6_v, xp=jnp),
            jnp.asarray(tl),
            jnp.asarray(tb),
        ),
        (
            lambda a, b: kernel.free_ligands(a, b, *j3_args, vertices=j3_v, xp=jnp),
            jnp.asarray(tl3),
            jnp.asarray(tb3),
        ),
    ):
        in_loop, out_loop, velt_loop = barrier_counts(jax.make_jaxpr(fn_trace)(x_in, b_in).jaxpr)
        assert in_loop == 0 and velt_loop == 0 and out_loop > 0
