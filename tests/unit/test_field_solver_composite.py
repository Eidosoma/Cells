"""D147 for composite definitions (D156): the field solver a cells.model.resolved_pump_composite@1 declares.

validation/tissue/field_solver_choice.py decides a composite by its inner model
(cells.model.resolved_pump_composite@1 admits cells.model.resolved_pump_tissue@3 alone, which accepts field solver
versions 2 and 3). On the three free-offset composites of tests/field_solver_fixtures.py
(minimal, release and replacement, the last carrying cells.operator.scheduled_cell_replacement@1 and two
events), without stepping (the runs are test_field_solver_composite_runs.py):
1. a free-offset composite declares version 3 by default and is admitted: it binds the floor
   layout;
2. a held-bath composite is unchanged, and so is every composite world of the crossrev
   injection, volume, division and species sets and D150's fixtures (none has a free offset);
   a composite of any other inner model would stay outside the trigger;
3. "2" reproduces the legacy solver explicitly: the definition as built, and its own layout;
4. a checkpoint (here the start's) does not resume across a change of the declared solver,
   either way, directly or through a saved snapshot: validate_checkpoint refuses the other layout
   and branch_checkpoint the execution change, while the same branch without it is admitted.
"""

import jax
import pytest

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import parse_spec
from cells.execution.state import initialise
from cells.numerics.surface_field import FACTORED_SOLVER_ID, FLOOR_SOLVER_ID, SPARSE_SOLVER_ID
from tests.field_solver_fixtures import (
    minimal,
    refused_across_the_change,
    release,
    replacement,
    with_solver,
)
from validation.tissue import field_solver_choice as choice
from validation.tissue import secreted_species_fixtures as fx

FREE = dict(minimal=minimal, release=release, replacement=replacement)


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("name", sorted(FREE))
def test_a_free_offset_composite_declares_version_3_and_is_admitted(name):
    built = FREE[name]()
    assert built["model"]["id"] == cs.MODEL_ID and choice.in_family(built)
    laws = [op.get("law") or op.get("id") for op in built["model"]["operators"]]
    assert laws == (
        ["cells.operator.scheduled_cell_replacement@1"] if name == "replacement" else []
    )
    assert choice.free_field_offsets(built) == 1
    assert built["execution"]["field_solver"] == FACTORED_SOLVER_ID
    auto = choice.declare(built)
    assert auto["execution"]["field_solver"] == FLOOR_SOLVER_ID
    assert choice.declare(built, "3") == auto
    assert with_solver(auto, FACTORED_SOLVER_ID) == built  # Nothing else differs.
    assert type(initialise(parse_spec(auto)).layout).__name__.endswith("FloorLayout")
    with pytest.raises(ValueError, match="no floor variant"):  # FR-17 stage 1: refused by name.
        choice.declare(with_solver(built, SPARSE_SOLVER_ID))


def held_bath_composites():
    from validation.division import division_crossrev
    from validation.tissue import composite_crossrev as crossrev
    from validation.tissue import secreted_species_crossrev as species

    out = dict(
        secreting_cell=fx.secreting_cell(),
        face_free=fx.face_free(),
        heredity_chain=fx.heredity_chain(secreted=True),
    )
    builders = dict(
        injection=crossrev.injection_worlds,
        volume=crossrev.volume_worlds,
        division=division_crossrev.division_worlds,
        species=species.species_worlds,
    )
    for set_name, build in builders.items():
        for name, value in build().items():
            raw = value if isinstance(value, dict) else next(v for v in value if "model" in v)
            out[f"{set_name}/{name}"] = raw
    return out


HELD = held_bath_composites()


@pytest.mark.parametrize("name", sorted(HELD))
def test_a_held_bath_composite_is_unchanged(name):
    raw = HELD[name]
    assert raw["model"]["id"] == cs.MODEL_ID and choice.in_family(raw)
    assert choice.free_field_offsets(raw) == 0
    assert choice.declare(raw) == raw


def test_a_composite_of_another_inner_model_is_outside_the_trigger():
    other = dict(model=dict(id=cs.MODEL_ID, inner_model="another_model@1"), execution={})
    assert not choice.in_family(other)
    assert choice.solver_for(other) is None  # It keeps what it declares (here nothing).

    # D588 zero-buffer scatter barrier regression: NumPy vs compiled CPU JAX parity
    # on sub-molecule endpoints (`two_exact`, `four_exact`, `four_mixed`) across all
    # four overlapping/buffered total & increment unstage kernels (no XLA stock-first
    # scatter-add fusion). All cases share one (P=4, V=5) shape (1 XLA compile per
    # kernel), padding `two_exact` with two zero-transfer ports on disjoint voxels.
    import warnings

    import jax.numpy as jnp
    import numpy as np

    from cells.numerics import continuum_grid as cg

    v_vox = 1.0
    t_K = 310.0
    bp_d588 = cg.BufferedClosureParams(
        is_general=False,
        is_b4=np.asarray(True),
        lig_idx=np.array([0], dtype=np.int64),
        bind_idx=np.array([1], dtype=np.int64),
        unheld_idx=np.zeros((0,), dtype=np.int64),
        k_mM=np.array([1e-4], dtype=np.float64),
        k_on=np.array([1e8], dtype=np.float64),
        mu_base_prime=np.zeros((1,), dtype=np.float64),
        counts=np.zeros((1, 2, 1), dtype=np.float64),
        present=np.ones((1, 2), dtype=bool),
        log_beta=np.zeros((1, 2), dtype=np.float64),
        comp_l=np.ones((1, 1), dtype=np.float64),
        comp_b=np.ones((1, 1), dtype=np.float64),
        margin_vertices=np.zeros((0, 1), dtype=np.float64),
        step_matrix=np.zeros((0, 0), dtype=np.float64),
        step_from=np.zeros((0,), dtype=np.int64),
        step_ligand=np.zeros((0,), dtype=np.int64),
        step_kon=np.zeros((0,), dtype=np.float64),
        conservation=np.zeros((2, 0), dtype=np.float64),
    )
    jbp_d588 = bp_d588._replace(
        **{k: jnp.asarray(getattr(bp_d588, k)) for k in bp_d588._fields if k != "is_general"}
    )
    tick_d588 = 2.0**-56
    w_d4 = np.ones((4, 1), dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for is_inc, is_buf, kern_d588 in (
            (False, False, cg.unstage_ports_overlapping),
            (False, True, cg.unstage_ports_buffered),
            (True, False, cg.unstage_ports_overlapping_increment),
            (True, True, cg.unstage_ports_buffered_increment),
        ):
            def _eval_d588(*a, xp, _k=kern_d588, _b=is_buf):
                extra = ((bp_d588 if xp is np else jbp_d588),) if _b else ()
                return _k(*a, v_vox, t_K, *extra, xp=xp)

            jit_d588 = jax.jit(lambda *a, _fn=_eval_d588: _fn(*a, xp=jnp))
            s_d588 = 2 if is_buf else 1
            stk_d = np.ones((s_d588, 1, 1, 5), dtype=np.float64)
            base_d = (np.zeros(s_d588, dtype=np.float64),) if is_inc else ()
            for ticks_d588 in ((4, 4), (2, 2, 2, 2), (1, 1, 2, 4)):
                n_act = len(ticks_d588)
                for ord_d588 in (list(range(n_act)), list(reversed(range(n_act)))):
                    ends_act = np.array(ticks_d588, dtype=np.float64)[ord_d588] * tick_d588
                    if n_act == 2:
                        idx_d = np.array([[1], [1], [2], [3]], dtype=np.int64)
                        sig_d = np.array([0.5, 0.5, 1.0, 1.0], dtype=np.float64)
                        st_row = np.array([0.5, 0.5, 1.0, 1.0], dtype=np.float64)
                        fin_row = np.array([ends_act[0], ends_act[1], 1.0, 1.0], dtype=np.float64)
                    else:
                        idx_d = np.ones((4, 1), dtype=np.int64)
                        sig_d = np.full(4, 0.25, dtype=np.float64)
                        st_row = np.full(4, 0.25, dtype=np.float64)
                        fin_row = ends_act
                    st_d = np.vstack((st_row, st_row)) if is_buf else st_row[None, :]
                    fin_d = np.vstack((fin_row, st_row)) if is_buf else fin_row[None, :]
                    chg_d = st_d - fin_d
                    call_args = (
                        stk_d,
                        *base_d,
                        idx_d,
                        w_d4,
                        sig_d,
                        st_d,
                        chg_d if is_inc else fin_d,
                    )
                    expect_ok_d = (not is_inc) or bool(np.all(st_d - chg_d > 0.0))
                    np_res = [np.asarray(x) for x in _eval_d588(*call_args, xp=np)]
                    jx_res = [np.asarray(x) for x in jit_d588(*call_args)]
                    assert bool(np_res[5]) is expect_ok_d
                    assert bool(jx_res[5]) is expect_ok_d
                    assert np.array_equal(np_res[0], jx_res[0])
                    assert np.array_equal(np_res[4], jx_res[4])
                    if expect_ok_d:
                        assert float(np_res[0].ravel()[1]) == 2.0**-53
                        assert float(jx_res[0].ravel()[1]) == 2.0**-53
                        assert np.all(np.isfinite(jx_res[1])) and np.all(jx_res[1] >= 0.0)
                    else:
                        assert np.array_equal(jx_res[0], stk_d)
                        assert not jx_res[4].any()

        # D600 facilitated Newton step-cap AD regression: verify 0-ULP forward identity and
        # finite reverse-mode gradients (no 0 * inf = NaN and 0 non-finite VJP tape entries)
        # with jacrev == jacfwd across all four facilitated/immobile total & increment solvers.
        import math

        from cells.laws.reactions import rapid_binding as rb

        cap_c = cg.FACILITATED_STEP_CAP
        cap_pts = np.array(
            [0.0, 1e-310, 1e-300, 1e-200, 1e-154, 1e-15, 1.0, cap_c, np.nextafter(cap_c, np.inf),
             10.0, 1e100, np.inf],
            dtype=np.float64,
        )
        old_cap_np = np.minimum(1.0, cap_c / np.maximum(cap_pts, 1e-300))
        new_cap_np = cap_c / np.maximum(cap_pts, cap_c)
        assert np.array_equal(old_cap_np, new_cap_np)
        assert np.array_equal(
            np.asarray(jnp.minimum(1.0, cap_c / jnp.maximum(jnp.asarray(cap_pts), 1e-300))),
            np.asarray(cap_c / jnp.maximum(jnp.asarray(cap_pts), cap_c)),
        )
        cap_grad_fn = jax.jit(
            jax.grad(lambda du: jnp.sum((cap_c / jnp.maximum(jnp.max(jnp.abs(du)), cap_c)) * du))
        )
        for dv in (0.0, 1e-310, 1e-300, 1e-160, 1e-154, 1e-15, 1.0):
            gdv = np.asarray(cap_grad_fn(jnp.array([dv, 0.0], dtype=jnp.float64)))
            assert np.array_equal(gdv, np.array([1.0, 1.0], dtype=np.float64))

        ln10 = math.log(10.0)
        net_d600 = rb.network(
            ("H", "Mg"),
            (
                (
                    "ATP",
                    (
                        ("ATP", (), 0.0),
                        ("HATP", (("H", 1),), 6.5 * ln10),
                        ("MgATP", (("Mg", 1),), 4.0 * ln10),
                    ),
                    1000.0,
                    (("H", 1e9), ("Mg", 1e8)),
                ),
            ),
        )
        _, cl_d600, cb_d600 = rb.connected_sets(np.ones((1, 1), dtype=bool), net_d600["counts"])
        bp_g600 = cg.BufferedClosureParams(
            is_general=True,
            is_b4=np.asarray(False),
            lig_idx=np.array([0, 1], dtype=np.int64),
            bind_idx=np.array([2], dtype=np.int64),
            unheld_idx=np.zeros((0,), dtype=np.int64),
            k_mM=np.ones((1,), dtype=np.float64),
            k_on=np.ones((1,), dtype=np.float64),
            mu_base_prime=np.zeros((1,), dtype=np.float64),
            counts=net_d600["counts"],
            present=net_d600["present"],
            log_beta=net_d600["log_beta"],
            comp_l=cl_d600[:, :, 0],
            comp_b=cb_d600[:, :, 0],
            margin_vertices=net_d600["margin_vertices"],
            step_matrix=net_d600["step_matrix"],
            step_from=net_d600["step_from"],
            step_ligand=net_d600["step_ligand"],
            step_kon=net_d600["step_kon"],
            conservation=net_d600["conservation"],
        )
        jbp_g600 = bp_g600._replace(
            **{k: jnp.asarray(getattr(bp_g600, k)) for k in bp_g600._fields if k != "is_general"}
        )
        bc_d = cg.BC_DIRICHLET
        af_d = cg.precompute_adi_axis(1, bc_d, bc_d, np.array([0.2]), 1.0, 1.0)
        _, xbl_m, fbl_m, _ = cg.solve_buffered_equilibrium(
            np.array([[0.5]]), np.array([[1.2]]), bp_d588, xp=np
        )
        _, xbh_m, fbh_m, _ = cg.solve_buffered_equilibrium(
            np.array([[0.6]]), np.array([[1.1]]), bp_d588, xp=np
        )
        xbl_m, xbh_m = xbl_m[:, 0], xbh_m[:, 0]
        fbl_m, fbh_m = fbl_m[:, :, 0], fbh_m[:, :, 0]
        ctbl_m, ctbh_m = np.array([1.2]), np.array([1.1])
        nb_m6 = np.array([0.5, 1.0], dtype=np.float64)
        _, xbl_g, _, _ = cg.solve_buffered_equilibrium(
            np.array([[0.7], [0.9]]), np.array([[1.9]]), bp_g600, xp=np
        )
        _, xbh_g, _, _ = cg.solve_buffered_equilibrium(
            np.array([[0.9], [1.1]]), np.array([[1.9]]), bp_g600, xp=np
        )
        xbl_g, xbh_g = xbl_g[:, 0], xbh_g[:, 0]
        rl_g6 = np.array([0.3, 0.2], dtype=np.float64)
        nb_g6 = np.array([0.8, 1.0, 1.9], dtype=np.float64)

        def _sol_mt(a, xs, fs, *, xp):
            bp_u = bp_d588 if xp is np else jbp_d588
            return cg._be_1d_facilitated_monoprotic(
                a, xs, fs, xp.asarray(0.4), xp.asarray(af_d.r_int), bc_d, bc_d,
                xp.asarray(xbl_m), xp.asarray(xbh_m), xp.asarray(fbl_m), xp.asarray(fbh_m),
                xp.asarray(af_d.cp), xp.asarray(af_d.inv_d), xp.asarray(af_d.sm_z),
                xp.asarray(af_d.sm_v0), xp.asarray(af_d.sm_vn), xp.asarray(af_d.sm_inv_denom),
                xp.asarray(af_d.sub_neg), xp.asarray(ctbl_m), xp.asarray(ctbh_m),
                bp_u.k_mM, v_vox, xp=xp,
            )

        def _sol_mi(d, xs, fs, *, xp):
            bp_u = bp_d588 if xp is np else jbp_d588
            return cg._be_1d_facilitated_monoprotic_increment(
                d, xp.asarray(nb_m6), xs, fs, xp.asarray(0.4), xp.asarray(af_d.r_int), bc_d, bc_d,
                xp.asarray(xbl_m), xp.asarray(xbh_m), xp.asarray(fbl_m), xp.asarray(fbh_m),
                xp.asarray(af_d.cp), xp.asarray(af_d.inv_d), xp.asarray(af_d.sm_z),
                xp.asarray(af_d.sm_v0), xp.asarray(af_d.sm_vn), xp.asarray(af_d.sm_inv_denom),
                xp.asarray(af_d.sub_neg), xp.asarray(ctbl_m - nb_m6[1:]),
                xp.asarray(ctbh_m - nb_m6[1:]), bp_u.k_mM, v_vox, xp=xp,
            )

        def _sol_gt(a, us, xs, fs, *, xp):
            bp_u = bp_g600 if xp is np else jbp_g600
            return cg._be_1d_immobile_general(
                a, us, xs, fs, xp.asarray(rl_g6), bc_d, bc_d,
                xp.asarray(xbl_g), xp.asarray(xbh_g), bp_u, v_vox, xp=xp,
            )

        def _sol_gi(d, us, xs, fs, *, xp):
            bp_u = bp_g600 if xp is np else jbp_g600
            return cg._be_1d_immobile_general_increment(
                d, xp.asarray(nb_g6), us, xs, fs, xp.asarray(rl_g6), bc_d, bc_d,
                xp.asarray(xbl_g), xp.asarray(xbh_g), bp_u, v_vox, xp=xp,
            )

        am_in, dm_in, aux_m6, ag_in, dg_in, aux_g6 = [], [], [], [], [], []
        for hv, bv, l1v, l2v, bgv in ((0.3, 1.0, 0.6, 0.8, 1.8), (1e-4, 1.0, 1e-4, 1e-4, 1.8)):
            am6 = np.array([[[[hv]]], [[[bv]]]], dtype=np.float64)
            _, xsf, fsf, _ = cg.solve_buffered_equilibrium(
                am6[0:1].reshape(1, 1), am6[1:2].reshape(1, 1), bp_d588, xp=np
            )
            am_in.append(am6)
            dm_in.append(am6 - nb_m6[:, None, None, None])
            aux_m6.append((xsf.reshape((1, 1, 1, 1)), fsf.reshape((1, 2, 1, 1, 1))))
            ag6 = np.array([[[[l1v]]], [[[l2v]]], [[[bgv]]]], dtype=np.float64)
            ugf, xgf, fgf, _ = cg.solve_buffered_equilibrium(
                ag6[:2].reshape(2, 1), ag6[2:].reshape(1, 1), bp_g600, xp=np
            )
            ag_in.append(ag6)
            dg_in.append(ag6 - nb_g6[:, None, None, None])
            aux_g6.append(
                (ugf.reshape((2, 1, 1, 1)), xgf.reshape((2, 1, 1, 1)), fgf.reshape((1, 3, 1, 1, 1)))
            )

        for sol_fn, prim_list, aux_list in (
            (_sol_mt, am_in, aux_m6),
            (_sol_mi, dm_in, aux_m6),
            (_sol_gt, ag_in, aux_g6),
            (_sol_gi, dg_in, aux_g6),
        ):
            def _check_sol(x, *aux, _fn=sol_fn):
                def _sc(a):
                    o = _fn(a, *aux, xp=jnp)
                    return jnp.sum(o[0]) + jnp.sum(o[1]), (o[0], o[1], o[7])

                _, vjp_f, aux_o = jax.vjp(_sc, x, has_aux=True)
                (g_rev,) = vjp_f(jnp.asarray(1.0))
                g_fwd = jax.jacfwd(lambda a: _sc(a)[0])(x)
                flt = [
                    z for z in jax.tree.leaves(vjp_f)
                    if hasattr(z, "dtype") and jnp.issubdtype(z.dtype, jnp.floating)
                ]
                tape_bad = jnp.any(jnp.stack([jnp.any(~jnp.isfinite(z)) for z in flt]))
                return aux_o, g_rev, g_fwd, tape_bad

            j_check = jax.jit(_check_sol)
            for x_np, aux_np in zip(prim_list, aux_list, strict=True):
                np_o = sol_fn(x_np, *aux_np, xp=np)
                aux_j, gr_j, gf_j, bad_j = j_check(
                    jnp.asarray(x_np), *(jnp.asarray(z) for z in aux_np)
                )
                assert bool(np_o[7]) and bool(aux_j[2])
                assert not bool(bad_j)
                gr_n, gf_n = np.asarray(gr_j), np.asarray(gf_j)
                assert np.all(np.isfinite(gr_n)) and np.all(np.isfinite(gf_n))
                rel_g = float(np.max(np.abs(gr_n - gf_n)) / max(1.0, float(np.max(np.abs(gf_n)))))
                assert rel_g < 1e-13
                assert np.allclose(np.asarray(aux_j[0]), np_o[0], rtol=1e-14, atol=1e-14)
                assert np.allclose(np.asarray(aux_j[1]), np_o[1], rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("name", sorted(FREE))
def test_the_legacy_solver_is_reproduced_explicitly(name):
    built = FREE[name]()
    legacy = choice.declare(built, "2")
    assert legacy == built and choice.solver_for(built, "2") == FACTORED_SOLVER_ID
    assert not type(initialise(parse_spec(legacy)).layout).__name__.endswith("FloorLayout")


@pytest.mark.parametrize("version", [FACTORED_SOLVER_ID, FLOOR_SOLVER_ID, SPARSE_SOLVER_ID])
def test_a_checkpoint_does_not_resume_across_a_solver_change(version, tmp_path):
    raw = with_solver(minimal(), version)
    refused_across_the_change(raw, initialise(parse_spec(raw)), tmp_path / "start")
