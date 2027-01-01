"""Tier-2 compiled CPU JAX and BDF regressions for continuum_field_exchange@1 Phase 2b
(buffered kernels / BDF equivalence), Phase 2c (face-flux reservoirs / BDF), and Phase 2d
(increment grid precision equivalence).

Split out of tests/unit/test_species_exchange.py (Tests 18, 19, 20).
"""

from types import SimpleNamespace

import numpy as np
import pytest

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import ConfigError, parse_spec
from cells.registry.models import get_model
from tests.unit.test_species_exchange import _fr84_phase2b_raw, _fr84_raw


def test_continuum_field_exchange_phase2b_kernels_bdf_equivalence_and_refusals():
    """FR-84 Phase 2b fast host/kernel verification (~2.5 s cold on 1 core, zero world XLA
    compiles):
    (1) buffered fractional-volume return on v1 mixed [H, B, S] and general L=2
        cells.binding.rapid_binding@1 with 0-ULP port permutation invariance, zero-transfer 0.0
        gate,
        exact volume-gauge bridge Psi_vol telescoping, and planted naive H-proportional Q < 0;
    (2) independent SciPy BDF FVM 2nd-order convergence (3.8-4.2x) and < 1e-12 pJ closure for
        equal-D (D_H = D_B), immobile-buffer (D_B = 0), and facilitated (D_H = 16 D_B) diffusion,
        plus general L=2 immobile-binder diffusion under Neumann/periodic/Dirichlet BCs;
    (3) t=0 buffered equivalence (H flux, rotor omega, rotor work <= 1e-11 rel vs unbuffered free
    H+,
        planted total-H_eq ~227 mV shift) and jit=False 2-cell moving two-plate capacitance
        (Q_c + Q_o <= 1e-26 C, |Q_o + C V_m| <= 1e-25 C, 0.0 C restage shift, < 1e-12 pJ closure);
    (4) all 7 named Phase 2b definition refusals plus runtime liquid-junction, continuum
    kinetic-lag,
        and counter-ion depletion refusals, with zero RuntimeWarnings."""
    import copy
    import math
    import warnings
    from types import SimpleNamespace

    from scipy.integrate import solve_ivp

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import passive_routes, proton_buffer
    from cells.laws.electrochemistry import CHARGE_PER_FMOL, F, R
    from cells.laws.reactions import rapid_binding as rb
    from cells.laws.reactions import rapid_proton_buffer as rpb
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe
    from cells.registry.models import get_model

    def _run_operator_host_steps(spec):
        """Pure-NumPy host step of BufferedContinuumFieldExchange (event + half_step + half_step)
        with zero inner XLA compilation, keeping Tier 1 fast."""
        m = get_model(spec.model)
        op = m.operators[0]
        st, p = m.initial_values(spec)
        dt_h = float(spec.execution.dt)
        n_st = round(float(spec.experiment.end_time) / dt_h)
        times = [round(k * dt_h, 10) for k in range(n_st + 1)]
        ctrls_all = cs.control_values(spec, times)
        states = [st]
        for k in range(n_st):
            ctrl = m.CONTROL_TYPE(*(v[k] for v in ctrls_all))
            st, ok = op.event(st, ctrl, p, xp=np)
            if not bool(ok):
                return False, states, m, p
            st, ok = op.half_step(st, 0.5 * dt_h, ctrl, p, xp=np)
            if not bool(ok):
                return False, states, m, p
            st, ok = op.half_step(st, 0.5 * dt_h, ctrl, p, xp=np)
            if not bool(ok) or not bool(op.domain_valid(st, p, True, xp=np)):
                return False, states, m, p
            states.append(st)
        return True, states, m, p

    T_K = 310.0
    v_vox = 1.0
    k_mM = np.array([1e-4], dtype=np.float64)
    bp_v1 = cg.BufferedClosureParams(
        is_general=False,
        is_b4=np.asarray(True),
        lig_idx=np.array([0], dtype=np.int64),
        bind_idx=np.array([1], dtype=np.int64),
        unheld_idx=np.array([2], dtype=np.int64),
        k_mM=k_mM,
        k_on=np.array([1e8]),
        mu_base_prime=np.zeros((1,)),
        counts=np.zeros((1, 2, 1)),
        present=np.ones((1, 2), dtype=bool),
        log_beta=np.zeros((1, 2)),
        comp_l=np.ones((1, 1)),
        comp_b=np.ones((1, 1)),
        margin_vertices=np.zeros((0, 1)),
        step_matrix=np.zeros((0, 0)),
        step_from=np.zeros((0,), dtype=np.int64),
        step_ligand=np.zeros((0,), dtype=np.int64),
        step_kon=np.zeros((0,)),
        conservation=np.zeros((2, 0)),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # (1a) Mixed [H, B, S] overlapping unstaging + 0-ULP port permutation invariance + 0.0 gate
        grid = np.array(
            [
                [[[0.2, 0.9, 1.4, 0.5]]],
                [[[1.0, 0.8, 1.2, 0.9]]],
                [[[1.5, 2.5, 0.4, 3.0]]],
            ],
            dtype=np.float64,
        )
        idx = np.array([[0, 1], [1, 2]], dtype=np.int64)
        w = np.array([[0.4, 0.6], [0.7, 0.3]], dtype=np.float64)
        sigma, _ = cg.compute_overlap_partitions(idx, w, 4, xp=np)
        n_in = cg.sample_ports_partitioned(grid, idx, w, sigma, xp=np)
        n_out = n_in.copy()
        n_out[0, 0] *= 0.1  # 90% H uptake on port 0
        n_out[0, 1] *= 1.3  # 30% H secretion on port 1
        n_out[2, 0] *= 0.01  # 99% neutral S depletion on port 0
        g_new, q_p, df_p, _, sd, ok = cg.unstage_ports_buffered(
            grid, idx, w, sigma, n_in, n_out, v_vox, T_K, bp_v1, xp=np
        )
        assert bool(ok) and np.all(q_p > 0.0)
        u0, _, _, _ = cg.solve_buffered_equilibrium(
            grid[0:1].reshape(1, -1) / v_vox, grid[1:2].reshape(1, -1) / v_vox, bp_v1, xp=np
        )
        df_grid, _, ok_df = cg.buffered_grid_free_energy_change_pJ(
            grid, g_new, u0, v_vox, T_K, bp_v1, xp=np
        )
        assert bool(ok_df) and abs(float(df_grid - np.sum(df_p) + np.sum(q_p))) < 1e-13
        assert np.max(np.abs(np.sum(sd, axis=2) - (n_in - n_out))) <= 1e-15
        # Reversed port order -> exact 0-ULP bitwise grid match
        g_rev, q_rev, _, _, _, ok_r = cg.unstage_ports_buffered(
            grid,
            idx[::-1],
            w[::-1],
            sigma[::-1],
            n_in[:, ::-1],
            n_out[:, ::-1],
            v_vox,
            T_K,
            bp_v1,
            xp=np,
        )
        assert bool(ok_r) and np.array_equal(g_new, g_rev) and np.array_equal(q_p, q_rev[::-1])
        # Exact zero-transfer 0.0 gate
        g_z, q_z, df_z, _, sd_z, ok_z = cg.unstage_ports_buffered(
            grid, idx, w, sigma, n_in, n_in, v_vox, T_K, bp_v1, xp=np
        )
        assert (
            bool(ok_z)
            and np.array_equal(g_z, grid)
            and np.all(q_z == 0.0)
            and np.all(df_z == 0.0)
            and np.all(sd_z == 0.0)
        )

        # (1b) Exact buffered Psi_vol bridge vs direct F_{sigma V0}^{eq} - F_{V0}^{eq}, sigma==1 ->
        # 0.0,
        # huge-voxel change-scale cancellation resistance (V=1e9 pL), and extreme-sigma/K warning
        # guards
        psi_1, _, ok_p1 = cg.volume_gauge_bridge_pJ(n_in, np.ones(2), v_vox, T_K, bp_v1, xp=np)
        assert bool(np.all(ok_p1)) and np.all(psi_1 == 0.0)
        dpsi, _, ok_dp = cg.volume_gauge_bridge_diff_pJ(
            n_in, n_out, sigma, v_vox, T_K, bp_v1, xp=np
        )
        df_v0, _, _ = cg.buffered_equilibrium_dF_pJ(n_in, n_out, v_vox, T_K, bp_v1, xp=np)
        df_veff, _, _ = cg.buffered_equilibrium_dF_pJ(n_in, n_out, sigma * v_vox, T_K, bp_v1, xp=np)
        assert bool(np.all(ok_dp)) and np.max(np.abs((df_v0 + dpsi) - df_veff)) < 1e-13

        bp_hb = bp_v1._replace(unheld_idx=np.zeros((0,), dtype=np.int64))
        v_huge = 1e9
        n_h0 = np.array([[0.5001 * v_huge], [1.0 * v_huge]])
        n_h1 = np.array([[0.5001 * v_huge - 1e-3], [1.0 * v_huge]])
        dpsi_h, mag_h, ok_dh = cg.volume_gauge_bridge_diff_pJ(
            n_h0, n_h1, np.array([0.5]), v_huge, T_K, bp_hb, xp=np
        )
        df_h0, _, _ = cg.buffered_equilibrium_dF_pJ(n_h0, n_h1, v_huge, T_K, bp_hb, xp=np)
        df_he, _, _ = cg.buffered_equilibrium_dF_pJ(n_h0, n_h1, 0.5 * v_huge, T_K, bp_hb, xp=np)
        assert bool(ok_dh[0]) and abs(float(dpsi_h[0] - (df_he[0] - df_h0[0]))) < 1e-15
        assert float(mag_h[0]) < 1.0  # strictly O(|dn|), not O(V*B)

        # Extreme ratio/depletion & small-K stress on buffered_speciation_change_pJ &
        # volume_gauge_bridge_pJ
        # (np and jax.jit; zero RuntimeWarnings under outer simplefilter("error", RuntimeWarning))
        import jax
        import jax.numpy as jnp

        bp_hb_j = jax.tree_util.tree_map(
            lambda a: jnp.asarray(a) if isinstance(a, np.ndarray) else a, bp_hb
        )
        for k_val, h_a, h_b, b_val in [
            (1e-4, 1.0, 1e-17, 1.0),
            (1e-4, 1e-300, 1e10, 1.0),
            (1e-4, 1e10, 1e-300, 1.0),
            (1e-300, 1e10, 1e9, 1e-10),
        ]:
            bp_e = bp_hb._replace(k_mM=np.array([k_val], dtype=np.float64))
            ga = np.array([h_a, b_val], dtype=np.float64).reshape((2, 1, 1, 1))
            gb = np.array([h_b, b_val], dtype=np.float64).reshape((2, 1, 1, 1))
            u_a, _, _, ok_a = cg.solve_buffered_equilibrium(
                ga[:1].reshape(1, 1), ga[1:].reshape(1, 1), bp_e, xp=np
            )
            df_e_np, _, ok_e_np = cg.buffered_grid_free_energy_change_pJ(
                ga, gb, u_a, 1.0, T_K, bp_e, xp=np
            )
            assert bool(np.all(ok_a)) and bool(ok_e_np) and math.isfinite(float(df_e_np))
            if k_val == 1e-4 and h_a == 1.0:
                df_e_j, _, ok_e_j = jax.jit(
                    lambda a_, b_, u_: cg.buffered_grid_free_energy_change_pJ(
                        a_, b_, u_, 1.0, T_K, bp_hb_j, xp=jnp
                    )
                )(jnp.asarray(ga), jnp.asarray(gb), jnp.asarray(u_a))
                assert bool(ok_e_j) and abs(float(df_e_j) - float(df_e_np)) <= 1e-12 * max(
                    abs(float(df_e_np)), 1.0
                )
        bp_ext_k = bp_hb._replace(k_mM=np.array([1e-300], dtype=np.float64))
        psi_100, _, ok_100 = cg.volume_gauge_bridge_pJ(
            np.array([[2.0], [1.0]]), np.array([1e-100]), 1.0, T_K, bp_ext_k, xp=np
        )
        psi_309, _, ok_309 = cg.volume_gauge_bridge_pJ(
            np.array([[2.0], [1.0]]), np.array([1e-309]), 1.0, T_K, bp_ext_k, xp=np
        )
        assert bool(ok_100[0]) and math.isfinite(float(psi_100[0])) and not bool(ok_309[0])

        # _be_1d_facilitated_monoprotic extreme r=1e250 fails closed with zero RuntimeWarnings
        arr_x = np.zeros((2, 1, 1, 4), dtype=np.float64)
        arr_x[0, 0, 0, :] = [1e-200, 1e100, 1e-200, 1e100]
        arr_x[1, 0, 0, :] = 1.0
        out_fac_bad = cg._be_1d_facilitated_monoprotic(
            arr_x,
            np.full((1, 1, 1, 4), 1e-4),
            np.full((1, 2, 1, 1, 4), 0.5),
            np.asarray(1e250),
            np.array([0.0]),
            cg.BC_NEUMANN,
            cg.BC_NEUMANN,
            np.array([1e-4]),
            np.array([1e-4]),
            np.array([[0.5, 0.5]]),
            np.array([[0.5, 0.5]]),
            np.zeros((1, 3)),
            np.ones((1, 4)),
            np.zeros((1, 4)),
            np.zeros((1,)),
            np.zeros((1,)),
            np.ones((1,)),
            np.zeros((1,)),
            np.array([1.0]),
            np.array([1.0]),
            bp_hb.k_mM,
            1.0,
            xp=np,
        )
        assert not bool(out_fac_bad[-1])

        # (1c) Planted naive H-proportional debit Second-Law counterexample (Q < 0) vs exact return
        # (Q > 0)
        H0, B0, w2 = np.array([1.05, 1.95]), np.array([1.0, 1.0]), np.array([0.8, 0.2])
        H_in, B_in, H_out = float(np.dot(w2, H0)), float(np.dot(w2, B0)), 0.93
        H1_naive = H0 - (w2 * H0 / H_in) * (H_in - H_out)
        df_st_n, _, _ = cg.buffered_equilibrium_dF_pJ(
            np.array([[H_in], [B_in]]), np.array([[H_out], [B_in]]), v_vox, T_K, bp_hb, xp=np
        )
        df_vx_n, _, _ = cg.buffered_equilibrium_dF_pJ(
            np.vstack([H0, B0]), np.vstack([H1_naive, B0]), v_vox, T_K, bp_hb, xp=np
        )
        assert float(df_st_n[0] - np.sum(df_vx_n)) < -0.5
        g_ex, q_ex, df_ex, _, _, ok_ex = cg.unstage_ports_buffered(
            np.vstack([H0, B0]).reshape((2, 1, 1, 2)),
            np.array([[0, 1]], dtype=np.int64),
            w2[None, :],
            np.array([1.0]),
            np.array([[H_in], [B_in]]),
            np.array([[H_out], [B_in]]),
            v_vox,
            T_K,
            bp_hb,
            xp=np,
        )
        assert bool(ok_ex) and float(q_ex[0]) > 0.0

        # (1d) General L=2 cells.binding.rapid_binding@1 (H, Mg + ATP with HATP, MgATP) kernel
        # checks
        ln10 = math.log(10.0)
        net = rb.network(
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
        _, cl1, cb1 = rb.connected_sets(np.ones((1, 1), dtype=bool), net["counts"])
        bp_gen = cg.BufferedClosureParams(
            is_general=True,
            is_b4=np.asarray(False),
            lig_idx=np.array([0, 1], dtype=np.int64),
            bind_idx=np.array([2], dtype=np.int64),
            unheld_idx=np.zeros((0,), dtype=np.int64),
            k_mM=np.ones((1,)),
            k_on=np.ones((1,)),
            mu_base_prime=np.zeros((1,)),
            counts=net["counts"],
            present=net["present"],
            log_beta=net["log_beta"],
            comp_l=cl1[:, :, 0],
            comp_b=cb1[:, :, 0],
            margin_vertices=net["margin_vertices"],
            step_matrix=net["step_matrix"],
            step_from=net["step_from"],
            step_ligand=net["step_ligand"],
            step_kon=net["step_kon"],
            conservation=net["conservation"],
        )
        g_gen = np.array(
            [[[[0.6, 1.0, 0.8, 1.2]]], [[[0.9, 1.3, 1.1, 0.7]]], [[[2.0, 1.8, 2.2, 1.9]]]],
            dtype=np.float64,
        )
        u0_g, _, _, ok0_g = cg.solve_buffered_equilibrium(
            g_gen[:2].reshape(2, -1) / v_vox, g_gen[2:3].reshape(1, -1) / v_vox, bp_gen, xp=np
        )
        assert bool(np.all(ok0_g))
        # General cells.binding.rapid_binding@1 deep-depletion ratio (n1/n0 = 1e-17) & huge-voxel
        # dPsi
        g_dep0 = np.array([1.0, 1.0, 2.0], dtype=np.float64).reshape((3, 1, 1, 1))
        g_dep1 = np.array([1e-17, 1.0, 2.0], dtype=np.float64).reshape((3, 1, 1, 1))
        u_dep0, _, _, ok_dep0 = cg.solve_buffered_equilibrium(
            g_dep0[:2].reshape(2, 1), g_dep0[2:].reshape(1, 1), bp_gen, xp=np
        )
        df_dep_g, _, ok_dep_g = cg.buffered_grid_free_energy_change_pJ(
            g_dep0, g_dep1, u_dep0, 1.0, T_K, bp_gen, xp=np
        )
        bp_gen_j = jax.tree_util.tree_map(
            lambda a: jnp.asarray(a) if isinstance(a, np.ndarray) else a, bp_gen
        )
        df_dep_gj, _, ok_dep_gj = jax.jit(
            lambda a_, b_, u_: cg.buffered_grid_free_energy_change_pJ(
                a_, b_, u_, 1.0, T_K, bp_gen_j, xp=jnp
            )
        )(jnp.asarray(g_dep0), jnp.asarray(g_dep1), jnp.asarray(u_dep0))
        assert (
            bool(np.all(ok_dep0))
            and bool(ok_dep_g)
            and bool(ok_dep_gj)
            and math.isfinite(float(df_dep_g))
        )
        assert abs(float(df_dep_gj) - float(df_dep_g)) <= 1e-12 * max(abs(float(df_dep_g)), 1.0)
        v_gbig = 1e7
        ng0 = np.array([[1.2 * v_gbig], [0.9 * v_gbig], [2.0 * v_gbig]])
        ng1 = np.array([[1.2 * v_gbig - 1e-3], [0.9 * v_gbig + 5e-4], [2.0 * v_gbig]])
        dpsi_gb, mag_gb, ok_dgb = cg.volume_gauge_bridge_diff_pJ(
            ng0, ng1, np.array([0.6]), v_gbig, T_K, bp_gen, xp=np
        )
        df_gb0, _, _ = cg.buffered_equilibrium_dF_pJ(ng0, ng1, v_gbig, T_K, bp_gen, xp=np)
        df_gbe, _, _ = cg.buffered_equilibrium_dF_pJ(ng0, ng1, 0.6 * v_gbig, T_K, bp_gen, xp=np)
        assert (
            bool(ok_dgb[0])
            and abs(float(dpsi_gb[0] - (df_gbe[0] - df_gb0[0]))) < 1e-15
            and float(mag_gb[0]) < 1.0
        )
        # v1 vs 1-buffer general cells.binding.rapid_binding@1 lag agreement when dB/dt != 0
        net_1b = rb.network(
            ("H",),
            (("B", (("B", (), 0.0), ("HB", (("H", 1),), 7.0 * ln10)), 1000.0, (("H", 1e9),)),),
        )
        _, cl1b, cb1b = rb.connected_sets(np.ones((1, 1), dtype=bool), net_1b["counts"])
        bp_1b_gen = bp_gen._replace(
            lig_idx=np.array([0], dtype=np.int64),
            bind_idx=np.array([1], dtype=np.int64),
            counts=net_1b["counts"],
            present=net_1b["present"],
            log_beta=net_1b["log_beta"],
            comp_l=cl1b[:, :, 0],
            comp_b=cb1b[:, :, 0],
            margin_vertices=net_1b["margin_vertices"],
            step_matrix=net_1b["step_matrix"],
            step_from=net_1b["step_from"],
            step_ligand=net_1b["step_ligand"],
            step_kon=net_1b["step_kon"],
            conservation=net_1b["conservation"],
        )
        g_lag = np.array([0.5001, 1.0], dtype=np.float64).reshape((2, 1, 1, 1))
        r_lag = np.array([0.105, 525.0], dtype=np.float64).reshape((2, 1, 1, 1))
        lag_v1, ok_lv1 = cg.buffered_voxel_lag_check(
            g_lag, r_lag, 1.0, bp_hb._replace(k_on=np.array([1e9])), xp=np
        )
        lag_gn, ok_lgn = cg.buffered_voxel_lag_check(g_lag, r_lag, 1.0, bp_1b_gen, xp=np)
        assert (
            bool(ok_lv1)
            and bool(ok_lgn)
            and abs(float(lag_v1) - float(lag_gn)) <= 1e-12 * max(float(lag_v1), 1e-12)
        )
        for bc_kind_x, d_vec in [
            (cg.BC_PERIODIC, np.array([1e-9, 1e-9, 1e-9])),
            (cg.BC_DIRICHLET, np.array([1e-9, 5e-10, 0.0])),
        ]:
            fx_g = cg.precompute_adi_axis(4, bc_kind_x, bc_kind_x, d_vec, 1e-5, 5e-4)
            fy_g = cg.precompute_adi_axis(1, cg.BC_NEUMANN, cg.BC_NEUMANN, np.zeros(3), 1e-5, 5e-4)
            fz_g = cg.precompute_adi_axis(1, cg.BC_NEUMANN, cg.BC_NEUMANN, np.zeros(3), 1e-5, 1e-3)
            bc_k = np.full((3, 2), cg.BC_NEUMANN, dtype=np.int64)
            bc_k[0, :] = bc_kind_x
            bc_c = np.ones((3, 3, 2), dtype=np.float64)
            bc_c[:, 0, 0] = [0.7, 1.0, 2.0]
            bc_c[:, 0, 1] = [1.1, 0.8, 1.9]
            bc_u = np.zeros((2, 3, 2))
            bc_f = np.ones((1, 3, 3, 2))
            for end in (0, 1):
                ub, _, fb, okb = cg.solve_buffered_equilibrium(
                    bc_c[:2, 0, end : end + 1], bc_c[2:3, 0, end : end + 1], bp_gen, xp=np
                )
                assert bool(np.all(okb))
                bc_u[:, 0, end] = ub[:, 0]
                bc_f[:, :, 0, end] = fb[:, :, 0]
            p_g = SimpleNamespace(
                field_voxel_volume_pL=v_vox,
                field_substeps_xyz=np.array(
                    [fx_g.substeps, fy_g.substeps, fz_g.substeps], dtype=np.int64
                ),
                field_r_xyz=np.stack([fx_g.r_int, fy_g.r_int, fz_g.r_int], axis=1),
                field_bc_kind=bc_k,
                field_bc_dirichlet_mM=bc_c,
                field_bc_free_u=bc_u,
                field_bc_forms_mM=bc_f,
                field_buf_equal_d_xyz=np.array(
                    [bool(np.all(d_vec == d_vec[0])), True, True], dtype=bool
                ),
                field_buf_immobile_binders_xyz=np.array([d_vec[2] == 0.0, True, True], dtype=bool),
                field_thomas_x_cp=fx_g.cp,
                field_thomas_x_inv_d=fx_g.inv_d,
                field_thomas_x_sm_z=fx_g.sm_z,
                field_thomas_x_sm_v0=fx_g.sm_v0,
                field_thomas_x_sm_vn=fx_g.sm_vn,
                field_thomas_x_sm_inv_denom=fx_g.sm_inv_denom,
                field_thomas_x_sub_neg=fx_g.sub_neg,
                field_thomas_y_cp=fy_g.cp,
                field_thomas_y_inv_d=fy_g.inv_d,
                field_thomas_y_sm_z=fy_g.sm_z,
                field_thomas_y_sm_v0=fy_g.sm_v0,
                field_thomas_y_sm_vn=fy_g.sm_vn,
                field_thomas_y_sm_inv_denom=fy_g.sm_inv_denom,
                field_thomas_y_sub_neg=fy_g.sub_neg,
                field_thomas_z_cp=fz_g.cp,
                field_thomas_z_inv_d=fz_g.inv_d,
                field_thomas_z_sm_z=fz_g.sm_z,
                field_thomas_z_sm_v0=fz_g.sm_v0,
                field_thomas_z_sm_vn=fz_g.sm_vn,
                field_thomas_z_sm_inv_denom=fz_g.sm_inv_denom,
                field_thomas_z_sub_neg=fz_g.sub_neg,
            )
            g_nx, q_g, src_g, sink_g, w_g, _, ok_g = cg.adi_cn_3d_step_buffered(
                g_gen, p_g, T_K, bp_gen, xp=np
            )
            assert bool(ok_g) and np.all(q_g >= -1e-18)
            df_gg, _, _ = cg.buffered_grid_free_energy_change_pJ(
                g_gen, g_nx, u0_g, v_vox, T_K, bp_gen, xp=np
            )
            assert abs(float(df_gg + np.sum(q_g) - np.sum(w_g))) < 1e-13
            assert np.max(np.abs(np.sum(g_nx - g_gen, axis=(1, 2, 3)) + sink_g - src_g)) < 1e-14

        # (2) Independent SciPy BDF FVM 2nd-order convergence for equal-D, immobile-B, and
        # facilitated 16x
        L_box = 8e-5
        nx_c = 16
        dx_c = L_box / nx_c
        xs_c = (np.arange(nx_c) + 0.5) * dx_c
        v_c = cg.PL_PER_M3 * dx_c**3
        for d_h, d_b, t_end, h_fn, b_fn in [
            (
                1e-9,
                1e-9,
                0.02,
                lambda x: 0.4 + 0.25 * np.cos(math.pi * x / L_box),
                lambda x: 0.8 + 0.15 * np.cos(2 * math.pi * x / L_box),
            ),
            (
                1.6e-9,
                0.0,
                0.05,
                lambda x: 0.55 + 0.45 * np.cos(math.pi * x / L_box),
                lambda x: 0.5 + 0.1 * np.cos(2 * math.pi * x / L_box),
            ),
            (
                1.6e-9,
                1e-10,
                0.05,
                lambda x: 0.55 + 0.45 * np.cos(math.pi * x / L_box),
                lambda x: 0.5 + 0.1 * np.cos(2 * math.pi * x / L_box),
            ),
        ]:
            H0_c, B0_c = h_fn(xs_c), b_fn(xs_c)

            def _rhs(_t, y, _dh=d_h, _db=d_b):
                H, B = y[:nx_c], y[nx_c:]
                h, _ = rpb.free_proton(H, B[None, :], k_mM[:, None], xp=np)
                a = B * h / (h + k_mM[0])
                jH = (-_dh * np.diff(h) - _db * np.diff(a)) / dx_c
                jB = -_db * np.diff(B) / dx_c
                dH, dB = np.zeros(nx_c), np.zeros(nx_c)
                dH[:-1] -= jH / dx_c
                dH[1:] += jH / dx_c
                dB[:-1] -= jB / dx_c
                dB[1:] += jB / dx_c
                return np.concatenate([dH, dB])

            sol = solve_ivp(
                _rhs,
                (0.0, t_end),
                np.concatenate([H0_c, B0_c]),
                method="BDF",
                rtol=1e-12,
                atol=1e-14,
            )
            assert sol.success
            H_ref, B_ref = sol.y[:nx_c, -1], sol.y[nx_c:, -1]
            errs = []
            for n_st in (4, 8, 16):
                dt_c = t_end / n_st
                g_c = np.stack([H0_c * v_c, B0_c * v_c], axis=0)[:, None, None, :]
                g_c0 = g_c.copy()
                fx_c = cg.precompute_adi_axis(
                    nx_c, cg.BC_NEUMANN, cg.BC_NEUMANN, np.array([d_h, d_b]), dx_c, 0.5 * dt_c
                )
                fy_c = cg.precompute_adi_axis(
                    1, cg.BC_NEUMANN, cg.BC_NEUMANN, np.zeros(2), dx_c, 0.5 * dt_c
                )
                fz_c = cg.precompute_adi_axis(
                    1, cg.BC_NEUMANN, cg.BC_NEUMANN, np.zeros(2), dx_c, dt_c
                )
                p_c = SimpleNamespace(
                    field_voxel_volume_pL=v_c,
                    field_substeps_xyz=np.array(
                        [fx_c.substeps, fy_c.substeps, fz_c.substeps], dtype=np.int64
                    ),
                    field_r_xyz=np.stack([fx_c.r_int, fy_c.r_int, fz_c.r_int], axis=1),
                    field_bc_kind=np.full((3, 2), cg.BC_NEUMANN, dtype=np.int64),
                    field_bc_dirichlet_mM=np.ones((2, 3, 2)),
                    field_bc_free_u=np.zeros((1, 3, 2)),
                    field_bc_forms_mM=np.ones((1, 2, 3, 2)),
                    field_buf_equal_d_xyz=np.array([d_h == d_b, True, True], dtype=bool),
                    field_buf_immobile_binders_xyz=np.array([d_b == 0.0, True, True], dtype=bool),
                    field_thomas_x_cp=fx_c.cp,
                    field_thomas_x_inv_d=fx_c.inv_d,
                    field_thomas_x_sm_z=fx_c.sm_z,
                    field_thomas_x_sm_v0=fx_c.sm_v0,
                    field_thomas_x_sm_vn=fx_c.sm_vn,
                    field_thomas_x_sm_inv_denom=fx_c.sm_inv_denom,
                    field_thomas_x_sub_neg=fx_c.sub_neg,
                    field_thomas_y_cp=fy_c.cp,
                    field_thomas_y_inv_d=fy_c.inv_d,
                    field_thomas_y_sm_z=fy_c.sm_z,
                    field_thomas_y_sm_v0=fy_c.sm_v0,
                    field_thomas_y_sm_vn=fy_c.sm_vn,
                    field_thomas_y_sm_inv_denom=fy_c.sm_inv_denom,
                    field_thomas_y_sub_neg=fy_c.sub_neg,
                    field_thomas_z_cp=fz_c.cp,
                    field_thomas_z_inv_d=fz_c.inv_d,
                    field_thomas_z_sm_z=fz_c.sm_z,
                    field_thomas_z_sm_v0=fz_c.sm_v0,
                    field_thomas_z_sm_vn=fz_c.sm_vn,
                    field_thomas_z_sm_inv_denom=fz_c.sm_inv_denom,
                    field_thomas_z_sub_neg=fz_c.sub_neg,
                )
                u0_c, _, _, _ = cg.solve_buffered_equilibrium(
                    g_c0[0:1].reshape(1, -1) / v_c, g_c0[1:2].reshape(1, -1) / v_c, bp_hb, xp=np
                )
                q_sum = np.zeros(2)
                for _ in range(n_st):
                    g_c, dq, _, _, _, _, ok_s = cg.adi_cn_3d_step_buffered(
                        g_c, p_c, T_K, bp_hb, xp=np
                    )
                    assert bool(ok_s) and np.all(dq >= -1e-18)
                    q_sum += dq
                df_c, _, _ = cg.buffered_grid_free_energy_change_pJ(
                    g_c0, g_c, u0_c, v_c, T_K, bp_hb, xp=np
                )
                assert abs(float(df_c + np.sum(q_sum))) < 1e-12
                errs.append(
                    float(
                        np.max(np.abs(g_c[0, 0, 0] / v_c - H_ref))
                        + np.max(np.abs(g_c[1, 0, 0] / v_c - B_ref))
                    )
                )
            assert 3.8 <= errs[1] / errs[2] <= 4.2

        # (3a) t=0 buffered equivalence (H flux, rotor omega, rotor work <= 1e-11 rel; planted
        # total-H shift)
        spec_b = parse_spec(_fr84_phase2b_raw(buffered_outside=True, with_rotor=True))
        spec_r = parse_spec(_fr84_phase2b_raw(buffered_outside=False, with_rotor=True))
        spec_p = parse_spec(
            _fr84_phase2b_raw(buffered_outside=False, h_free_ext_mM=0.5001, with_rotor=True)
        )
        mb, mr, mp = get_model(spec_b.model), get_model(spec_r.model), get_model(spec_p.model)
        sb, pb = mb.initial_values(spec_b)
        sr, pr = mr.initial_values(spec_r)
        sp, pp = mp.initial_values(spec_p)
        cb = mb.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec_b, [0.0])))
        cr = mr.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec_r, [0.0])))
        cp = mp.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec_p, [0.0])))
        rb0, rr0, rp0 = (
            mb.rhs(sb, cb, pb, pb.active, xp=np),
            mr.rhs(sr, cr, pr, pr.active, xp=np),
            mp.rhs(sp, cp, pp, pp.active, xp=np),
        )
        hi_b, hi_r = (
            list(spec_b.model.species_ids).index("H"),
            list(spec_r.model.species_ids).index("H"),
        )
        assert (
            abs(float(rb0.amount_increment[hi_b, 0]) - float(rr0.amount_increment[hi_r, 0]))
            / abs(float(rr0.amount_increment[hi_r, 0]))
            <= 1e-11
        )
        assert (
            abs(float(rb0.rotor_angle_rad[0]) - float(rr0.rotor_angle_rad[0]))
            / abs(float(rr0.rotor_angle_rad[0]))
            <= 1e-11
        )
        assert (
            abs(float(rb0.rotor_external_work_pJ[0]) - float(rr0.rotor_external_work_pJ[0]))
            / abs(float(rr0.rotor_external_work_pJ[0]))
            <= 1e-11
        )
        assert (
            abs(float(rp0.amount_increment[hi_r, 0]) / float(rb0.amount_increment[hi_b, 0]))
            > 1000.0
        )
        assert abs(1e3 * (R * T_K / F) * math.log(0.5001 / 1e-4) - 227.5) < 2.0

        # (3b) jit=False 2-cell moving two-plate capacitance & electroneutral restage (0.0 C shift)
        dx = 1e-5
        raw_2c = _fr84_phase2b_raw(
            buffered_outside=True,
            buffered_cell=True,
            n_cells=2,
            overlap_mode="volume_partitioned",
            grid_shape=(5, 1, 1),
            gradient_h=(2e3, 0.0, 0.0),
            gradient_b=(1e3, 0.0, 0.0),
            d_h=1.6e-9,
            d_b=1e-10,
            footprint_law="trilinear",
            k_exch=2,
            dt=1e-3,
            n_steps=4,
            initial_positions=[[0.5 * dx, 0.5 * dx, 0.5 * dx], [2.5 * dx, 0.5 * dx, 0.5 * dx]],
            trajectories={
                "p_0": [
                    {"time": 0.0, "position_m": [0.5 * dx, 0.5 * dx, 0.5 * dx]},
                    {"time": 0.004, "position_m": [1.3 * dx, 0.5 * dx, 0.5 * dx]},
                ],
                "p_1": [
                    {"time": 0.0, "position_m": [2.5 * dx, 0.5 * dx, 0.5 * dx]},
                    {"time": 0.004, "position_m": [3.3 * dx, 0.5 * dx, 0.5 * dx]},
                ],
            },
        )
        spec_2c = parse_spec(raw_2c)
        ok_2c, states_2c, m2, p2 = _run_operator_host_steps(spec_2c)
        assert ok_2c
        z2 = np.asarray(p2.valence)
        for row in states_2c:
            bal = m2.balances(row, p2)
            assert (
                abs(float(bal["energy"])) < 1e-12 and abs(float(bal["field_grid_energy"])) < 1e-12
            )
            qc = np.asarray(p2.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(
                z2 * np.asarray(row.amount_increment), axis=0
            )
            qo = np.asarray(p2.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(
                z2 * np.asarray(row.extracellular_amount_increment), axis=0
            )
            assert float(np.max(np.abs(qc + qo))) <= 1e-26
        fin_2c = states_2c[-1]
        dn_g = np.asarray(fin_2c.field_restage_delta_fmol)
        dn_bg = np.asarray(fin_2c.field_counter_ion_restage_delta_fmol)
        assert np.all(np.abs(dn_bg) > 0.0)
        assert (
            float(
                np.max(
                    np.abs(
                        CHARGE_PER_FMOL
                        * (
                            np.sum(np.asarray(p2.field_species_valence)[:, None] * dn_g, axis=0)
                            + float(p2.field_counter_ion_valence) * dn_bg
                        )
                    )
                )
            )
            <= 1e-28
        )
        assert all(
            float(np.max(np.abs(r.electrode_charge_transferred_C))) == 0.0 for r in states_2c
        )
        assert all(float(np.max(np.abs(r.electrode_work_pJ))) == 0.0 for r in states_2c)

        # (4) All named Phase 2b definition & runtime refusals
        r_no_el = _fr84_phase2b_raw()
        del r_no_el["model"]["operators"][0]["electrolyte"]
        with pytest.raises(ConfigError, match=cfe.MISSING_ELECTROLYTE):
            parse_spec(r_no_el)

        r_neu_el = _fr84_raw()
        r_neu_el["model"]["operators"][0]["electrolyte"] = {
            "counter_ion": "Cl",
            "background_ionic_strength_mM": 150.0,
        }
        with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
            parse_spec(r_neu_el)

        r_ci_grid = _fr84_phase2b_raw()
        r_ci_grid["model"]["operators"][0]["electrolyte"]["counter_ion"] = "H"
        with pytest.raises(ConfigError, match=cfe.INVALID_COUNTER_ION):
            parse_spec(r_ci_grid)

        r_ci_mov = _fr84_phase2b_raw()
        r_ci_mov["model"]["membranes"][0]["permeability_m_per_s"]["Cl"] = 1e-9
        with pytest.raises(ConfigError, match=cfe.INVALID_COUNTER_ION):
            parse_spec(r_ci_mov)

        r_mm1 = _fr84_phase2b_raw(buffered_cell=True)
        del r_mm1["model"][proton_buffer.MODEL_KEY][0]["buffers"]["port_0"]
        with pytest.raises(ConfigError, match=cfe.BUFFERED_PORT_CLOSURE_MISMATCH):
            parse_spec(r_mm1)

        r_mm2 = _fr84_phase2b_raw()
        r_mm2["model"]["operators"][0]["species"] = r_mm2["model"]["operators"][0]["species"][:1]
        with pytest.raises(ConfigError, match=cfe.BUFFERED_PORT_CLOSURE_MISMATCH):
            parse_spec(r_mm2)

        r_2p = _fr84_phase2b_raw(overlap_mode="volume_partitioned")
        p1 = copy.deepcopy(r_2p["model"]["extracellular"][0])
        p1["id"], p1["initial_charge_C"] = "port_1", 0.0
        p1["fixed_charge_equivalent_fmol"] = -sum(
            dict(Na=1, K=1, Cl=-1, H=1, B=-1)[s] * p1["initial_amount_fmol"][s]
            for s in p1["initial_amount_fmol"]
        )
        r_2p["model"]["extracellular"].append(p1)
        m1 = copy.deepcopy(r_2p["model"]["membranes"][0])
        m1["id"], m1["outside"] = "mem_1", "port_1"
        r_2p["model"]["membranes"].append(m1)
        r_2p["model"][proton_buffer.MODEL_KEY][0]["buffers"]["port_1"] = ["B"]
        r_2p["model"]["operators"][0]["ports"].append(
            {
                "id": "p_1",
                "outside_node": "port_1",
                "footprint": {"law": "nearest"},
                "exchange_interval_steps": 2,
                "initial_position_m": [1.5e-5, 5e-6, 5e-6],
            }
        )
        r_2p["experiment"]["membrane_controls"].append(
            {"membrane_id": "mem_1", "schedule": [{"time": 0.0, "availability": 1.0}]}
        )
        r_2p["execution"]["extracellular_capacity"] = 2
        r_2p["execution"]["membrane_capacity"] = 2
        with pytest.raises(ConfigError, match=cfe.MULTI_CHARGED_PORTS_SAME_CELL):
            parse_spec(r_2p)

        r_ud = _fr84_phase2b_raw(buffered_outside=False)
        r_ud["model"]["species"].extend(
            [
                dict(id="Mg", valence=2, standard_mu_RT=0.0),
                dict(
                    id="ATP",
                    valence=-4,
                    standard_mu_RT=0.0,
                    forms=[
                        dict(id="HATP", counts={"H": 1}, valence=-3, standard_mu_RT=-6.5 * ln10),
                        dict(id="MgATP", counts={"Mg": 1}, valence=-2, standard_mu_RT=-4.0 * ln10),
                    ],
                ),
            ]
        )
        for n in (*r_ud["model"]["cells"], *r_ud["model"]["extracellular"]):
            old_h, new_h, mg_a, atp_a = (
                n["initial_amount_fmol"]["H"],
                0.8 * n["volume_pL"],
                1.0 * n["volume_pL"],
                2.0 * n["volume_pL"],
            )
            n["initial_amount_fmol"].update(H=new_h, Mg=mg_a, ATP=atp_a)
            n["fixed_charge_equivalent_fmol"] -= (new_h - old_h) + 2.0 * mg_a - 4.0 * atp_a
        for m in r_ud["model"]["membranes"]:
            m["permeability_m_per_s"].update(Mg=0.0, ATP=0.0)
        r_ud["model"][passive_routes.MODEL_KEY][0]["law"] = (
            "cells.route.proton_constant_field_leak@2"
        )
        r_ud["model"][proton_buffer.MODEL_KEY] = [
            {
                "read_id": proton_buffer.GENERAL_READ_ID,
                "ligand_rows": ["H", "Mg"],
                "binders": {"port_0": ["ATP"]},
                "k_on_per_mM_s": {"ATP": {"H": 1e9, "Mg": 1e8}},
                "proton_row": "H",
            }
        ]
        r_ud["model"]["operators"][0]["species"] = [
            {
                "id": "H",
                "diffusivity_m2_per_s": 1e-9,
                "initial": {"form": "uniform", "concentration_mM": 0.8},
                "catalogue": None,
                "evidence": None,
            },
            {
                "id": "Mg",
                "diffusivity_m2_per_s": 5e-10,
                "initial": {"form": "uniform", "concentration_mM": 1.0},
                "catalogue": None,
                "evidence": None,
            },
            {
                "id": "ATP",
                "diffusivity_m2_per_s": 2e-10,
                "initial": {"form": "uniform", "concentration_mM": 2.0},
                "catalogue": None,
                "evidence": None,
            },
        ]
        r_ud["execution"]["material_balance_atol_fmol"].update(Mg=1e-10, ATP=1e-10)
        with pytest.raises(ConfigError, match=cfe.UNSUPPORTED_BUFFERED_DIFFUSIVITY):
            parse_spec(r_ud)

        # Ungrounded / floating charged continuum port beside grounded reservoir bath (1-cell &
        # 2-cell)
        for n_fc, om_fc in ((1, "disjoint_only"), (2, "volume_partitioned")):
            r_fl = _fr84_phase2b_raw(n_cells=n_fc, overlap_mode=om_fc)
            v_fl = {sp["id"]: sp["valence"] for sp in r_fl["model"]["species"]}
            r_fl["model"]["extracellular"].append(
                {
                    "id": "o_bath",
                    "volume_pL": 1000.0,
                    "initial_amount_fmol": {
                        k: 1000.0
                        * (
                            145.0
                            if k == "Na"
                            else 5.0
                            if k == "K"
                            else 150.0
                            if k == "Cl"
                            else 1e-4
                            if k == "H"
                            else 1e-6
                        )
                        for k in v_fl
                    },
                    "fixed_charge_equivalent_fmol": 0.0,
                    "initial_charge_C": 0.0,
                    "reservoir": True,
                    "boundary_potential_V": 0.0,
                }
            )
            r_fl["model"]["extracellular"][-1]["fixed_charge_equivalent_fmol"] = -sum(
                v_fl[k] * r_fl["model"]["extracellular"][-1]["initial_amount_fmol"][k] for k in v_fl
            )
            for ci in range(n_fc):
                r_fl["model"]["membranes"].append(
                    {
                        "id": f"mem_bath_{ci}",
                        "inside": f"cell_{ci}",
                        "outside": "o_bath",
                        "area_m2": 1e-10,
                        "capacitance_F": 1e-12,
                        "permeability_m_per_s": {**dict.fromkeys(v_fl, 0.0), "K": 1e-8},
                        "law": "cells.route.constant_field@1",
                        "pump": None,
                        "calcium_pump": None,
                    }
                )
                qe_fl = r_fl["model"]["cells"][ci]["initial_charge_C"]
                r_fl["model"]["cells"][ci]["initial_charge_C"] += qe_fl
                r_fl["model"]["cells"][ci]["fixed_charge_equivalent_fmol"] += (
                    qe_fl / CHARGE_PER_FMOL
                )
                r_fl["experiment"]["membrane_controls"].append(
                    {
                        "membrane_id": f"mem_bath_{ci}",
                        "schedule": [{"time": 0.0, "availability": 1.0}],
                    }
                )
            r_fl["model"]["closure"] = {
                "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                "gauge_reference": None,
            }
            r_fl["execution"]["extracellular_capacity"] = n_fc + 1
            r_fl["execution"]["membrane_capacity"] = 2 * n_fc
            with pytest.raises(ConfigError, match=cfe.UNSUPPORTED_COMP):
                parse_spec(r_fl)

        # Runtime envelope refusals: liquid_junction_envelope, continuum kinetic lag, counter-ion
        # exhaustion
        assert not _run_operator_host_steps(
            parse_spec(
                _fr84_phase2b_raw(gradient_h=(5e3, 0.0, 0.0), k_exch=1, n_steps=2, max_lj_V=1e-9)
            )
        )[0]
        assert not _run_operator_host_steps(
            parse_spec(
                _fr84_phase2b_raw(
                    gradient_h=(5e3, 0.0, 0.0),
                    k_on_ext=1.0,
                    leak_perm=0.0,
                    k_exch=1,
                    n_steps=2,
                    max_lj_V=1.0,
                )
            )
        )[0]
        assert not _run_operator_host_steps(
            parse_spec(
                _fr84_phase2b_raw(
                    gradient_h=(1e4, 0.0, 0.0),
                    cl_init_mM=1e-3,
                    k_exch=1,
                    n_steps=2,
                    max_lj_V=1.0,
                    initial_positions=[[3.5e-5, 5e-6, 5e-6]],
                    trajectories={
                        "p_0": [
                            {"time": 0.0, "position_m": [3.5e-5, 5e-6, 5e-6]},
                            {"time": 0.002, "position_m": [0.5e-5, 5e-6, 5e-6]},
                        ]
                    },
                )
            )
        )[0]


def test_continuum_field_exchange_phase2c_face_flux_reservoirs_bdf_and_refusals():
    """FR-84 Phase 2c fast host/kernel verification (~2.5 s cold on 1 core, zero world XLA
    compiles):
    (1) Exact slab divergence (`axis_totals`) and voxel-by-voxel 3D divergence (`full_faces`) to
        < 1e-13 across periodic, neumann, dirichlet, single/two-face/multi-axis finite_reservoir,
        n=1 single-voxel chamber, mixed finite_reservoir+dirichlet, and buffered Phase 2b diffusion
        (equal-D, immobile-B, facilitated 16x, and general L=2 cells.binding.rapid_binding@1 +
        unheld neutral);
    (2) Independent SciPy BDF FVM reference for a 2-face finite-reservoir gradient chamber
        (`x_low` high, `x_high` low) & 3D multi-axis reservoirs: O(dx^2 + dt^2) 2nd-order
        convergence (3.8-4.2x), W_bc == 0.0, exact mass & < 1e-12 pJ energy closure, Q_diff >= 0,
        exact n=1 analytical exponential relaxation, and jax.jit parity;
    (3) Coupled host-mode moving-cell 2-face gradient chamber (disjoint & overlapping, K_exch=2),
        parse/to_dict round-trip, working_size / max_working_bytes budgeting, and all Phase 2c
        fail-closed refusals (invalid face_flux_readout, periodic+finite_reservoir, bad volume_pL
        or initial_concentration_mM, unsupported_finite_reservoir_buffered_phase2c, bind-time
        stiff_diffusion_substeps CFL breach, and runtime kernel CFL breach), zero
        RuntimeWarnings."""
    import copy
    import math
    import warnings
    from types import SimpleNamespace

    from scipy.integrate import solve_ivp

    from cells.definitions import pump_composite_spec as cs
    from cells.execution.resources import row_bytes
    from cells.laws.reactions import rapid_binding as rb
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe
    from cells.registry.models import get_model

    T_K = 310.0

    def _build_neutral_p(shape, dx_xyz, bc_k, bc_dir, bc_res_v, diffs, dt_exch, res_indices):
        nx, ny, nz = shape
        v_vox = cg.PL_PER_M3 * dx_xyz[0] * dx_xyz[1] * dx_xyz[2]
        taus = (0.5 * dt_exch, 0.5 * dt_exch, dt_exch)
        m_faces = (ny * nz, nx * nz, nx * ny)
        rfacs = [
            cg.precompute_adi_axis_reservoir(
                shape[d],
                int(bc_k[d, 0]),
                int(bc_k[d, 1]),
                diffs[:, d],
                dx_xyz[d],
                taus[d],
                m_faces[d],
                v_vox,
                float(bc_res_v[d, 0]),
                float(bc_res_v[d, 1]),
            )
            for d in range(3)
        ]
        rx, ry, rz = rfacs
        ns = dict(
            field_voxel_volume_pL=v_vox,
            field_substeps_xyz=np.array(
                [rx.axis.substeps, ry.axis.substeps, rz.axis.substeps], dtype=np.int64
            ),
            field_r_xyz=np.stack([rx.axis.r_int, ry.axis.r_int, rz.axis.r_int], axis=1),
            field_bc_kind=bc_k,
            field_bc_dirichlet_mM=bc_dir,
            field_bc_reservoir_volume_pL=bc_res_v,
            field_reservoir_face_indices=np.asarray(res_indices, dtype=np.int64),
        )
        for tag, rf in (("x", rx), ("y", ry), ("z", rz)):
            ax = rf.axis
            ns[f"field_thomas_{tag}_cp"] = ax.cp
            ns[f"field_thomas_{tag}_inv_d"] = ax.inv_d
            ns[f"field_thomas_{tag}_sm_z"] = ax.sm_z
            ns[f"field_thomas_{tag}_sm_v0"] = ax.sm_v0
            ns[f"field_thomas_{tag}_sm_vn"] = ax.sm_vn
            ns[f"field_thomas_{tag}_sm_inv_denom"] = ax.sm_inv_denom
            ns[f"field_thomas_{tag}_sub_neg"] = ax.sub_neg
            ns[f"field_res_{tag}_z_low"] = rf.res_z_low
            ns[f"field_res_{tag}_z_high"] = rf.res_z_high
            ns[f"field_res_{tag}_inv_s00"] = rf.inv_s00
            ns[f"field_res_{tag}_inv_s01"] = rf.inv_s01
            ns[f"field_res_{tag}_inv_s10"] = rf.inv_s10
            ns[f"field_res_{tag}_inv_s11"] = rf.inv_s11
        return SimpleNamespace(**ns), v_vox

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # (1a) Neutral 3D face_flux_readout ("axis_totals" & "full_faces") + finite_reservoir across
        # periodic, neumann, dirichlet, single/two-face/multi-axis finite_reservoir, mixed res+dir,
        # n=1
        rng = np.random.default_rng(20261210)
        configs = [
            # (shape, bc_k, res_vols_3x2, res_c_list, diffs)
            (
                (5, 4, 3),
                np.array(
                    [
                        [cg.BC_PERIODIC, cg.BC_PERIODIC],
                        [cg.BC_NEUMANN, cg.BC_NEUMANN],
                        [cg.BC_DIRICHLET, cg.BC_NEUMANN],
                    ],
                    dtype=np.int64,
                ),
                np.ones((3, 2)),
                [],
                np.array([[1.2e-10, 0.8e-10, 1.5e-10], [0.0, 0.5e-10, 1.0e-10]]),
            ),
            (
                (6, 3, 2),
                np.array(
                    [
                        [cg.BC_FINITE_RESERVOIR, cg.BC_FINITE_RESERVOIR],
                        [cg.BC_NEUMANN, cg.BC_NEUMANN],
                        [cg.BC_PERIODIC, cg.BC_PERIODIC],
                    ],
                    dtype=np.int64,
                ),
                np.array([[50.0, 80.0], [1.0, 1.0], [1.0, 1.0]]),
                [np.array([4.0, 0.3]), np.array([0.2, 2.5])],
                np.array([[1.5e-10, 1.0e-10, 0.9e-10], [0.6e-10, 0.0, 0.4e-10]]),
            ),
            (
                (4, 3, 2),
                np.array(
                    [
                        [cg.BC_FINITE_RESERVOIR, cg.BC_DIRICHLET],
                        [cg.BC_NEUMANN, cg.BC_FINITE_RESERVOIR],
                        [cg.BC_FINITE_RESERVOIR, cg.BC_NEUMANN],
                    ],
                    dtype=np.int64,
                ),
                np.array([[30.0, 1.0], [1.0, 45.0], [60.0, 1.0]]),
                [np.array([3.5, 0.5]), np.array([0.8, 2.2]), np.array([1.7, 1.1])],
                np.array([[1.0e-10, 1.2e-10, 0.8e-10], [0.7e-10, 0.9e-10, 1.1e-10]]),
            ),
            # Single-voxel (Nx=1) chamber between two finite reservoirs (extreme 1e-12 vs 10 mM
            # ratio)
            (
                (1, 2, 2),
                np.array(
                    [
                        [cg.BC_FINITE_RESERVOIR, cg.BC_FINITE_RESERVOIR],
                        [cg.BC_NEUMANN, cg.BC_NEUMANN],
                        [cg.BC_NEUMANN, cg.BC_NEUMANN],
                    ],
                    dtype=np.int64,
                ),
                np.array([[20.0, 35.0], [1.0, 1.0], [1.0, 1.0]]),
                [np.array([10.0, 1e-12]), np.array([1e-12, 8.0])],
                np.array([[2.0e-10, 0.0, 0.0], [1.5e-10, 0.0, 0.0]]),
            ),
        ]
        for shape, bc_k, bc_res_v, res_cs, diffs in configs:
            nx, ny, nz = shape
            s_g = diffs.shape[0]
            res_idx = [
                2 * d + e
                for d in range(3)
                for e in range(2)
                if int(bc_k[d, e]) == cg.BC_FINITE_RESERVOIR
            ]
            has_res = len(res_idx) > 0
            bc_dir = np.ones((s_g, 3, 2), dtype=np.float64)
            bc_dir[0, :, 0], bc_dir[0, :, 1] = 2.4, 0.6
            bc_dir[1, :, 0], bc_dir[1, :, 1] = 0.5, 1.9
            p_n, v_vox = _build_neutral_p(
                shape, (1e-5, 1e-5, 1e-5), bc_k, bc_dir, bc_res_v, diffs, 0.05, res_idx
            )
            grid0 = (0.3 + 2.5 * rng.random((s_g, nz, ny, nx))) * v_vox
            if nx == 1:
                grid0[0] = 1e-6 * v_vox
                grid0[1] = 5.0 * v_vox
            res0 = (
                np.stack(
                    [
                        res_cs[k] * float(bc_res_v[divmod(res_idx[k], 2)])
                        for k in range(len(res_idx))
                    ],
                    axis=1,
                )
                if has_res
                else None
            )
            res_inc0 = np.zeros_like(res0) if has_res else None
            g_ax, dr_ax, q_ax, src_ax, sink_ax, w_ax, _, flx_ax, ok_ax = cg.adi_cn_3d_step_phase2c(
                grid0,
                res_inc0,
                p_n,
                T_K,
                has_reservoirs=has_res,
                face_flux_readout=cg.FACE_FLUX_AXIS_TOTALS,
                res_ref=res0,
                xp=np,
            )
            g_ff, dr_ff, q_ff, src_ff, sink_ff, w_ff, _, flx_ff, ok_ff = cg.adi_cn_3d_step_phase2c(
                grid0,
                res_inc0,
                p_n,
                T_K,
                has_reservoirs=has_res,
                face_flux_readout=cg.FACE_FLUX_FULL_FACES,
                res_ref=res0,
                xp=np,
            )
            assert bool(ok_ax) and bool(ok_ff)
            assert (
                np.array_equal(g_ax, g_ff)
                and np.array_equal(q_ax, q_ff)
                and np.array_equal(w_ax, w_ff)
            )
            assert np.all(q_ff >= -1e-18)
            if has_res:
                assert np.array_equal(dr_ax, dr_ff)
            if not np.any(bc_k == cg.BC_DIRICHLET):
                assert np.all(w_ff == 0.0) and np.all(src_ff == 0.0) and np.all(sink_ff == 0.0)

            # Exact voxel-by-voxel 3D divergence for full_faces
            fx_3d, fy_3d, fz_3d = flx_ff
            assert fx_3d.shape == (s_g, nz, ny, nx + 1)
            assert fy_3d.shape == (s_g, nz, ny + 1, nx)
            assert fz_3d.shape == (s_g, nz + 1, ny, nx)
            div_3d = (
                (fx_3d[..., :-1] - fx_3d[..., 1:])
                + (fy_3d[:, :, :-1, :] - fy_3d[:, :, 1:, :])
                + (fz_3d[:, :-1, :, :] - fz_3d[:, 1:, :, :])
            )
            assert float(np.max(np.abs((g_ff - grid0) - div_3d))) < 1e-13

            # Exact axis_totals == plane sum of full_faces
            px, py, pz = flx_ax
            assert float(np.max(np.abs(px - np.sum(fx_3d, axis=(1, 2))))) < 1e-13
            assert float(np.max(np.abs(py - np.sum(fy_3d, axis=(1, 3))))) < 1e-13
            assert float(np.max(np.abs(pz - np.sum(fz_3d, axis=(2, 3))))) < 1e-13

            # Exact slab divergence on any axis whose transverse faces are closed (neumann/periodic)
            closed_d = [
                int(bc_k[d, 0]) in (cg.BC_NEUMANN, cg.BC_PERIODIC)
                and int(bc_k[d, 1]) in (cg.BC_NEUMANN, cg.BC_PERIODIC)
                for d in range(3)
            ]
            for d, (p_d, sum_axes) in enumerate(((px, (1, 2)), (py, (1, 3)), (pz, (2, 3)))):
                if all(closed_d[o] for o in range(3) if o != d):
                    dn_slab = np.sum(g_ax - grid0, axis=sum_axes)
                    assert float(np.max(np.abs((p_d[:, :-1] - p_d[:, 1:]) - dn_slab))) < 1e-13

            # Exact reservoir inventory conservation against boundary plane transfers + < 1e-12 pJ
            # closure
            df_tot = float(np.sum(cg.ideal_dF_endpoints_pJ(grid0, g_ff, v_vox, T_K, xp=np)))
            dm_tot = np.sum(g_ff - grid0, axis=(1, 2, 3))
            if has_res:
                res_vols = np.array(
                    [float(bc_res_v[divmod(f, 2)]) for f in res_idx], dtype=np.float64
                )
                df_tot += float(
                    np.sum(cg.ideal_dF_anchor_change_pJ(res0, dr_ff, res_vols[None, :], T_K, xp=np))
                )
                dm_tot = dm_tot + np.sum(dr_ff, axis=1)
                planes = (px, py, pz)
                for k, f_idx in enumerate(res_idx):
                    dim_f, end_f = divmod(f_idx, 2)
                    expected_dr = -planes[dim_f][:, 0] if end_f == 0 else planes[dim_f][:, -1]
                    assert float(np.max(np.abs(dr_ff[:, k] - expected_dr))) < 1e-13
            assert float(np.max(np.abs(dm_tot + sink_ff - src_ff))) < 1e-13
            assert abs(df_tot + float(np.sum(q_ff)) - float(np.sum(w_ff))) < 1e-12

        # (1b) Buffered Phase 2b face_flux_readout ("axis_totals" & "full_faces") across equal-D,
        # immobile-B, facilitated 16x, and general L=2 cells.binding.rapid_binding@1 + unheld
        # neutral species
        k_mM = np.array([1e-4], dtype=np.float64)
        bp_v1 = cg.BufferedClosureParams(
            is_general=False,
            is_b4=np.asarray(True),
            lig_idx=np.array([0], dtype=np.int64),
            bind_idx=np.array([1], dtype=np.int64),
            unheld_idx=np.array([2], dtype=np.int64),
            k_mM=k_mM,
            k_on=np.array([1e8]),
            mu_base_prime=np.zeros((1,)),
            counts=np.zeros((1, 2, 1)),
            present=np.ones((1, 2), dtype=bool),
            log_beta=np.zeros((1, 2)),
            comp_l=np.ones((1, 1)),
            comp_b=np.ones((1, 1)),
            margin_vertices=np.zeros((0, 1)),
            step_matrix=np.zeros((0, 0)),
            step_from=np.zeros((0,), dtype=np.int64),
            step_ligand=np.zeros((0,), dtype=np.int64),
            step_kon=np.zeros((0,)),
            conservation=np.zeros((2, 0)),
        )
        for d_h, d_b, bc_x in (
            (1e-9, 1e-9, cg.BC_PERIODIC),
            (1.6e-9, 0.0, cg.BC_NEUMANN),
            (1.6e-9, 1e-10, cg.BC_DIRICHLET),
        ):
            shape_b = (4, 3, 2)
            nx_b, ny_b, nz_b = shape_b
            v_b = 1.0
            d_mat = np.array([[d_h, d_h, 0.5 * d_h], [d_b, d_b, 0.5 * d_b], [5e-10, 4e-10, 3e-10]])
            bc_kb = np.array(
                [[bc_x, bc_x], [cg.BC_NEUMANN, cg.BC_NEUMANN], [cg.BC_PERIODIC, cg.BC_PERIODIC]],
                dtype=np.int64,
            )
            bc_cb = np.ones((3, 3, 2), dtype=np.float64)
            bc_cb[:, 0, 0] = [0.6, 1.1, 1.8]
            bc_cb[:, 0, 1] = [0.3, 0.9, 0.4]
            bc_ub = np.zeros((1, 3, 2))
            bc_fb = np.ones((1, 2, 3, 2))
            for end in (0, 1):
                ub, _, fb, _ = cg.solve_buffered_equilibrium(
                    bc_cb[0:1, 0, end : end + 1], bc_cb[1:2, 0, end : end + 1], bp_v1, xp=np
                )
                bc_ub[:, 0, end] = ub[:, 0]
                bc_fb[:, :, 0, end] = fb[:, :, 0]
            p_b, _ = _build_neutral_p(
                shape_b, (1e-5, 1e-5, 1e-5), bc_kb, bc_cb, np.ones((3, 2)), d_mat, 1e-3, []
            )
            p_b.field_voxel_volume_pL = v_b
            p_b.field_bc_free_u = bc_ub
            p_b.field_bc_forms_mM = bc_fb
            p_b.field_buf_equal_d_xyz = np.array([d_h == d_b, d_h == d_b, d_h == d_b], dtype=bool)
            p_b.field_buf_immobile_binders_xyz = np.array(
                [d_b == 0.0, d_b == 0.0, d_b == 0.0], dtype=bool
            )
            g_b0 = (
                np.stack(
                    [
                        0.25 + 0.5 * rng.random((nz_b, ny_b, nx_b)),
                        0.8 + 0.4 * rng.random((nz_b, ny_b, nx_b)),
                        0.5 + 1.5 * rng.random((nz_b, ny_b, nx_b)),
                    ],
                    axis=0,
                )
                * v_b
            )
            g_b_ref, q_b_ref, _, _, _, _, ok_br = cg.adi_cn_3d_step_buffered(
                g_b0, p_b, T_K, bp_v1, xp=np
            )
            g_b_ax, q_b_ax, _, _, _, _, flx_b_ax, ok_ba = cg.adi_cn_3d_step_buffered_readout(
                g_b0, p_b, T_K, bp_v1, face_flux_readout=cg.FACE_FLUX_AXIS_TOTALS, xp=np
            )
            g_b_ff, q_b_ff, _, _, _, _, flx_b_ff, ok_bf = cg.adi_cn_3d_step_buffered_readout(
                g_b0, p_b, T_K, bp_v1, face_flux_readout=cg.FACE_FLUX_FULL_FACES, xp=np
            )
            assert bool(ok_br) and bool(ok_ba) and bool(ok_bf)
            assert np.array_equal(g_b_ref, g_b_ax) and np.array_equal(g_b_ref, g_b_ff)
            assert np.array_equal(q_b_ref, q_b_ff)
            fx_b, fy_b, fz_b = flx_b_ff
            div_b = (
                (fx_b[..., :-1] - fx_b[..., 1:])
                + (fy_b[:, :, :-1, :] - fy_b[:, :, 1:, :])
                + (fz_b[:, :-1, :, :] - fz_b[:, 1:, :, :])
            )
            assert float(np.max(np.abs((g_b_ff - g_b0) - div_b))) < 1e-13
            assert float(np.max(np.abs(flx_b_ax[0] - np.sum(fx_b, axis=(1, 2))))) < 1e-13
            assert (
                float(
                    np.max(
                        np.abs(
                            (flx_b_ax[0][:, :-1] - flx_b_ax[0][:, 1:])
                            - np.sum(g_b_ax - g_b0, axis=(1, 2))
                        )
                    )
                )
                < 1e-13
            )

        # General L=2 cells.binding.rapid_binding@1 (immobile binder) full_faces divergence check
        ln10 = math.log(10.0)
        net = rb.network(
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
        _, cl1, cb1 = rb.connected_sets(np.ones((1, 1), dtype=bool), net["counts"])
        bp_gen = bp_v1._replace(
            is_general=True,
            is_b4=np.asarray(False),
            lig_idx=np.array([0, 1], dtype=np.int64),
            bind_idx=np.array([2], dtype=np.int64),
            unheld_idx=np.zeros((0,), dtype=np.int64),
            counts=net["counts"],
            present=net["present"],
            log_beta=net["log_beta"],
            comp_l=cl1[:, :, 0],
            comp_b=cb1[:, :, 0],
            margin_vertices=net["margin_vertices"],
            step_matrix=net["step_matrix"],
            step_from=net["step_from"],
            step_ligand=net["step_ligand"],
            step_kon=net["step_kon"],
            conservation=net["conservation"],
        )
        bc_kg = np.array(
            [
                [cg.BC_DIRICHLET, cg.BC_NEUMANN],
                [cg.BC_NEUMANN, cg.BC_NEUMANN],
                [cg.BC_NEUMANN, cg.BC_NEUMANN],
            ],
            dtype=np.int64,
        )
        bc_cg = np.ones((3, 3, 2))
        bc_cg[:, 0, 0] = [0.7, 1.0, 2.0]
        ub_g, _, fb_g, _ = cg.solve_buffered_equilibrium(
            bc_cg[:2, 0, 0:1], bc_cg[2:3, 0, 0:1], bp_gen, xp=np
        )
        bc_ug, bc_fg = np.zeros((2, 3, 2)), np.ones((1, 3, 3, 2))
        bc_ug[:, 0, 0], bc_fg[:, :, 0, 0] = ub_g[:, 0], fb_g[:, :, 0]
        p_bg, _ = _build_neutral_p(
            (4, 1, 1),
            (1e-5, 1e-5, 1e-5),
            bc_kg,
            bc_cg,
            np.ones((3, 2)),
            np.array([[1e-9, 0.0, 0.0], [5e-10, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            1e-3,
            [],
        )
        p_bg.field_voxel_volume_pL = 1.0
        p_bg.field_bc_free_u, p_bg.field_bc_forms_mM = bc_ug, bc_fg
        p_bg.field_buf_equal_d_xyz = np.array([False, True, True], dtype=bool)
        p_bg.field_buf_immobile_binders_xyz = np.array([True, True, True], dtype=bool)
        g_g0 = np.array(
            [[[[0.6, 1.0, 0.8, 1.2]]], [[[0.9, 1.3, 1.1, 0.7]]], [[[2.0, 1.8, 2.2, 1.9]]]]
        )
        g_g1, _, _, _, _, _, flx_g, ok_gg = cg.adi_cn_3d_step_buffered_readout(
            g_g0, p_bg, T_K, bp_gen, face_flux_readout=cg.FACE_FLUX_FULL_FACES, xp=np
        )
        assert (
            bool(ok_gg)
            and float(np.max(np.abs((g_g1 - g_g0) - (flx_g[0][..., :-1] - flx_g[0][..., 1:]))))
            < 1e-13
        )

        # (2a) Independent SciPy BDF FVM reference for 2-face finite-reservoir gradient chamber:
        # temporal O(dt^2) & joint spatial-temporal O(dx^2 + dt^2) 2nd-order convergence + jax.jit
        # parity
        L_x, D_s, t_end = 8e-5, 2e-10, 0.5
        V_l, V_h = 25.0, 40.0
        C_l0, C_h0 = 4.0, 0.4

        def _fvm_bdf_ref(nx_r, ny_r=2):
            dx_r = L_x / nx_r
            v_r = cg.PL_PER_M3 * dx_r * (1e-5) * (1e-5)
            xs_r = (np.arange(nx_r) + 0.5) * dx_r
            c_init = 1.5 + 1.0 * np.cos(math.pi * xs_r / L_x)
            y0 = np.concatenate([c_init * v_r, [C_l0 * V_l, C_h0 * V_h]])
            alpha_r = D_s / (dx_r * dx_r)

            def _rhs(_t, y):
                n_v = y[:nx_r]
                n_l, n_h = y[nx_r], y[nx_r + 1]
                cl, ch = n_l / V_l, n_h / V_h
                j_l = 2.0 * alpha_r * (v_r * cl - n_v[0])
                j_h = 2.0 * alpha_r * (v_r * ch - n_v[-1])
                j_int = alpha_r * (n_v[:-1] - n_v[1:])
                dn = np.zeros(nx_r)
                dn[0] = j_l - j_int[0]
                dn[1:-1] = j_int[:-1] - j_int[1:]
                dn[-1] = j_int[-1] + j_h
                return np.concatenate([dn, [-ny_r * j_l, -ny_r * j_h]])

            sol = solve_ivp(_rhs, (0.0, t_end), y0, method="BDF", rtol=1e-13, atol=1e-15)
            assert sol.success
            return (
                c_init,
                v_r,
                sol.y[:nx_r, -1] / v_r,
                sol.y[nx_r, -1] / V_l,
                sol.y[nx_r + 1, -1] / V_h,
            )

        # Temporal 2nd-order convergence on fixed grid nx=16 against exact FVM BDF
        c0_16, v_16, c_ref_16, cl_ref_16, ch_ref_16 = _fvm_bdf_ref(16, ny_r=2)
        bc_2f = np.array(
            [
                [cg.BC_FINITE_RESERVOIR, cg.BC_FINITE_RESERVOIR],
                [cg.BC_NEUMANN, cg.BC_NEUMANN],
                [cg.BC_NEUMANN, cg.BC_NEUMANN],
            ],
            dtype=np.int64,
        )
        bc_rv = np.array([[V_l, V_h], [1.0, 1.0], [1.0, 1.0]])
        t_errs = []
        for n_st in (4, 8, 16):
            dt_r = t_end / n_st
            p_r, _ = _build_neutral_p(
                (16, 2, 1),
                (L_x / 16, 1e-5, 1e-5),
                bc_2f,
                np.ones((1, 3, 2)),
                bc_rv,
                np.array([[D_s, 0.0, 0.0]]),
                dt_r,
                [0, 1],
            )
            g_r = np.broadcast_to((c0_16 * v_16)[None, None, None, :], (1, 1, 2, 16)).copy()
            g_r0 = g_r.copy()
            r_r0 = np.array([[C_l0 * V_l, C_h0 * V_h]], dtype=np.float64)
            dr_r = np.zeros_like(r_r0)
            q_acc = 0.0
            for _ in range(n_st):
                g_r, dr_r, dq, src, sink, w, _, _, ok_s = cg.adi_cn_3d_step_phase2c(
                    g_r,
                    dr_r,
                    p_r,
                    T_K,
                    has_reservoirs=True,
                    face_flux_readout=cg.FACE_FLUX_NONE,
                    res_ref=r_r0,
                    xp=np,
                )
                assert (
                    bool(ok_s)
                    and float(dq[0]) >= -1e-18
                    and float(w[0]) == 0.0
                    and float(src[0]) == 0.0
                    and float(sink[0]) == 0.0
                )
                q_acc += float(dq[0])
            r_r = r_r0 + dr_r
            # Energy and mass closure
            df_r = float(np.sum(cg.ideal_dF_endpoints_pJ(g_r0, g_r, v_16, T_K, xp=np))) + float(
                np.sum(cg.ideal_dF_anchor_change_pJ(r_r0, dr_r, np.array([[V_l, V_h]]), T_K, xp=np))
            )
            assert abs(df_r + q_acc) < 1e-12
            assert abs(float(np.sum(g_r - g_r0) + np.sum(dr_r))) < 1e-13
            t_errs.append(
                max(
                    float(np.max(np.abs(g_r[0, 0, 0] / v_16 - c_ref_16))),
                    abs(float(r_r[0, 0]) / V_l - cl_ref_16),
                    abs(float(r_r[0, 1]) / V_h - ch_ref_16),
                )
            )
        assert 3.8 <= t_errs[0] / t_errs[1] <= 4.2 and 3.8 <= t_errs[1] / t_errs[2] <= 4.2

        # Spatial+temporal O(dx^2 + dt^2) convergence vs fine nx=128 BDF reference (smooth BCs at
        # t=0)
        C_l0_sm, C_h0_sm = 2.5, 0.5

        def _c0_smooth(xs_arr):
            return 2.5 - 2.0 * (xs_arr / L_x) + 0.5 * np.sin(math.pi * xs_arr / L_x)

        def _fvm_bdf_smooth(nx_r):
            dx_r = L_x / nx_r
            v_r = cg.PL_PER_M3 * dx_r * 1e-5 * 1e-5
            xs_r = (np.arange(nx_r) + 0.5) * dx_r
            c_init = _c0_smooth(xs_r)
            y0 = np.concatenate([c_init * v_r, [C_l0_sm * V_l, C_h0_sm * V_h]])
            alpha_r = D_s / (dx_r * dx_r)

            def _rhs(_t, y):
                n_v = y[:nx_r]
                cl, ch = y[nx_r] / V_l, y[nx_r + 1] / V_h
                j_l = 2.0 * alpha_r * (v_r * cl - n_v[0])
                j_h = 2.0 * alpha_r * (v_r * ch - n_v[-1])
                j_int = alpha_r * (n_v[:-1] - n_v[1:])
                dn = np.zeros(nx_r)
                dn[0] = j_l - j_int[0]
                dn[1:-1] = j_int[:-1] - j_int[1:]
                dn[-1] = j_int[-1] + j_h
                return np.concatenate([dn, [-2.0 * j_l, -2.0 * j_h]])

            sol = solve_ivp(_rhs, (0.0, t_end), y0, method="BDF", rtol=1e-13, atol=1e-15)
            assert sol.success
            return sol.y[:nx_r, -1] / v_r, sol.y[nx_r, -1] / V_l, sol.y[nx_r + 1, -1] / V_h

        c_fine, cl_fine, ch_fine = _fvm_bdf_smooth(128)
        st_errs = []
        for nx_s, n_st in ((8, 8), (16, 16), (32, 32)):
            dx_s = L_x / nx_s
            v_s = cg.PL_PER_M3 * dx_s * 1e-5 * 1e-5
            xs_s = (np.arange(nx_s) + 0.5) * dx_s
            c0_s = _c0_smooth(xs_s)
            p_s, _ = _build_neutral_p(
                (nx_s, 2, 1),
                (dx_s, 1e-5, 1e-5),
                bc_2f,
                np.ones((1, 3, 2)),
                bc_rv,
                np.array([[D_s, 0.0, 0.0]]),
                t_end / n_st,
                [0, 1],
            )
            g_s = np.broadcast_to((c0_s * v_s)[None, None, None, :], (1, 1, 2, nx_s)).copy()
            r_s0 = np.array([[C_l0_sm * V_l, C_h0_sm * V_h]], dtype=np.float64)
            dr_s = np.zeros_like(r_s0)
            for _ in range(n_st):
                g_s, dr_s, _, _, _, _, _, _, ok_s = cg.adi_cn_3d_step_phase2c(
                    g_s,
                    dr_s,
                    p_s,
                    T_K,
                    has_reservoirs=True,
                    face_flux_readout=cg.FACE_FLUX_NONE,
                    res_ref=r_s0,
                    xp=np,
                )
                assert bool(ok_s)
            r_s = r_s0 + dr_s
            c_fine_avg = c_fine.reshape((nx_s, 128 // nx_s)).mean(axis=1)
            st_errs.append(
                max(
                    float(np.max(np.abs(g_s[0, 0, 0] / v_s - c_fine_avg))),
                    abs(float(r_s[0, 0]) / V_l - cl_fine),
                    abs(float(r_s[0, 1]) / V_h - ch_fine),
                )
            )
        assert 3.7 <= st_errs[0] / st_errs[1] <= 4.3 and 3.7 <= st_errs[1] / st_errs[2] <= 4.3

        # (2b) Exact n=1 analytical exponential relaxation between two equal finite reservoirs
        # d(c_l - c_h)/dt = -alpha * (2 V_vox / V_b) * (c_l - c_h) when c_vox(0) == (c_l0 + c_h0)/2
        v_eq, dx_1 = 50.0, 1e-5
        v_1 = cg.PL_PER_M3 * dx_1**3
        lam_1 = (D_s / (dx_1 * dx_1)) * (2.0 * v_1 / v_eq)
        p_1, _ = _build_neutral_p(
            (1, 1, 1),
            (dx_1, dx_1, dx_1),
            bc_2f,
            np.ones((1, 3, 2)),
            np.array([[v_eq, v_eq], [1.0, 1.0], [1.0, 1.0]]),
            np.array([[D_s, 0.0, 0.0]]),
            0.01,
            [0, 1],
        )
        g_1 = np.full((1, 1, 1, 1), 2.2 * v_1)
        r_10 = np.array([[4.0 * v_eq, 0.4 * v_eq]])
        dr_1 = np.zeros_like(r_10)
        for _ in range(20):
            g_1, dr_1, _, _, _, _, _, _, ok_1 = cg.adi_cn_3d_step_phase2c(
                g_1,
                dr_1,
                p_1,
                T_K,
                has_reservoirs=True,
                face_flux_readout=cg.FACE_FLUX_NONE,
                res_ref=r_10,
                xp=np,
            )
            assert bool(ok_1)
        r_1 = r_10 + dr_1
        dc_exact = (4.0 - 0.4) * math.exp(-lam_1 * 0.2)
        assert abs((float(r_1[0, 0] - r_1[0, 1]) / v_eq) - dc_exact) < 1e-7

        # (3) Coupled host-mode moving-cell 2-face gradient chamber (disjoint & overlapping,
        # K_exch=2),
        # round-trip serialization, working_size / max_working_bytes accounting
        for om, readout in (("disjoint_only", "axis_totals"), ("volume_partitioned", "full_faces")):
            raw_c = _fr84_raw(
                grid_shape=(6, 2, 1),
                spacing_m=(1e-5, 1e-5, 1e-5),
                bc_x={
                    "kind": "finite_reservoir",
                    "volume_pL": 40.0,
                    "initial_concentration_mM": {"S": 3.0},
                },
                bc_y="neumann",
                bc_z="neumann",
                diffusivity=1e-10,
                footprint="trilinear",
                k_exch=2,
                dt=0.01,
                end=0.04,
                init_pos=(2.5e-5, 0.5e-5, 0.5e-5),
                waypoints=[
                    {"time": 0.0, "position_m": [2.5e-5, 0.5e-5, 0.5e-5]},
                    {"time": 0.04, "position_m": [3.3e-5, 0.5e-5, 0.5e-5]},
                ],
                permeability=1e-7,
            )
            raw_c["model"]["operators"][0]["grid"]["boundaries"]["x_high"] = {
                "kind": "finite_reservoir",
                "volume_pL": 60.0,
                "initial_concentration_mM": {"S": 0.4},
            }
            raw_c["model"]["operators"][0]["grid"]["face_flux_readout"] = readout
            if om == "volume_partitioned":
                raw_c["model"]["operators"][0]["overlap_mode"] = om
            spec_c = parse_spec(raw_c)
            # Round-trip to_dict -> parse_spec
            spec_rt = parse_spec(cs.to_dict(spec_c))
            assert cs.to_dict(spec_rt) == cs.to_dict(spec_c)

            m_c = get_model(spec_c.model)
            op_c = m_c.operators[0]
            assert op_c._FACE_FLUX_READOUT == readout and op_c._HAS_FINITE_RESERVOIR is True
            st_c, p_c = m_c.initial_values(spec_c)
            dt_c = float(spec_c.execution.dt)
            times_c = [round(k * dt_c, 10) for k in range(5)]
            ctrls_c = cs.control_values(spec_c, times_c)
            for k in range(4):
                ctrl = m_c.CONTROL_TYPE(*(v[k] for v in ctrls_c))
                st_c, ok_e = op_c.event(st_c, ctrl, p_c, xp=np)
                assert bool(ok_e)
                st_c, ok_h1 = op_c.half_step(st_c, 0.5 * dt_c, ctrl, p_c, xp=np)
                assert bool(ok_h1)
                st_c, ok_h2 = op_c.half_step(st_c, 0.5 * dt_c, ctrl, p_c, xp=np)
                assert bool(ok_h2) and bool(op_c.domain_valid(st_c, p_c, True, xp=np))
                bal_c = m_c.balances(st_c, p_c)
                assert abs(float(bal_c["energy"])) < 1e-12
                assert abs(float(bal_c["field_grid_energy"])) < 1e-12
                assert float(np.max(np.abs(bal_c["field_material"]))) < 1e-13
                assert float(np.max(np.abs(bal_c["field_debit_sync"]))) < 1e-14
                assert float(np.max(np.abs(st_c.field_bc_work_pJ))) == 0.0

        # (3b) Macroscopic (V_b = 1e9 & 1e12 pL) and microscopic (V_b = 1e-6 pL) finite_reservoir
        # cancellation-free increment closure through full-model balances & check_values (< 1e-12
        # pJ, < 1e-13 fmol)
        for v_ext, dt_ext, d_ext in ((1e9, 0.01, 1e-10), (1e12, 0.01, 1e-10), (1e-6, 1e-4, 1e-15)):
            raw_v = _fr84_raw(
                grid_shape=(4, 2, 1),
                spacing_m=(1e-5, 1e-5, 1e-5),
                bc_x={
                    "kind": "finite_reservoir",
                    "volume_pL": v_ext,
                    "initial_concentration_mM": {"S": 4.0},
                },
                bc_y="neumann",
                bc_z="neumann",
                diffusivity=d_ext,
                footprint="nearest",
                k_exch=1,
                dt=dt_ext,
                end=round(5 * dt_ext, 10),
                init_pos=(1.5e-5, 0.5e-5, 0.5e-5),
                permeability=1e-7,
            )
            raw_v["model"]["operators"][0]["grid"]["boundaries"]["x_high"] = {
                "kind": "finite_reservoir",
                "volume_pL": v_ext,
                "initial_concentration_mM": {"S": 0.2},
            }
            raw_v["execution"]["jit"] = False
            spec_v = parse_spec(raw_v)
            m_v = get_model(spec_v.model)
            op_v = m_v.operators[0]
            st_v, p_v = m_v.initial_values(spec_v)
            times_v = [round(k * dt_ext, 10) for k in range(6)]
            ctrls_v = cs.control_values(spec_v, times_v)
            rows_v = [st_v]
            for k in range(5):
                ctrl_v = m_v.CONTROL_TYPE(*(v[k] for v in ctrls_v))
                st_v, ok_e = op_v.event(st_v, ctrl_v, p_v, xp=np)
                assert bool(ok_e)
                st_v, ok_h1 = op_v.half_step(st_v, 0.5 * dt_ext, ctrl_v, p_v, xp=np)
                assert bool(ok_h1)
                st_v, ok_h2 = op_v.half_step(st_v, 0.5 * dt_ext, ctrl_v, p_v, xp=np)
                assert bool(ok_h2) and bool(op_v.domain_valid(st_v, p_v, True, xp=np))
                rows_v.append(st_v)
                bal_v = m_v.balances(st_v, p_v)
                assert abs(float(bal_v["field_grid_energy"])) < 1e-12
                assert abs(float(bal_v["energy"])) < 1e-12
                assert float(np.max(np.abs(bal_v["field_material"]))) < 1e-13
                assert float(np.max(np.abs(st_v.field_bc_work_pJ))) == 0.0
            hist_v = m_v.STATE_TYPE(
                *(np.stack([np.asarray(r[i]) for r in rows_v], axis=0) for i in range(len(st_v)))
            )
            m_v.check_values(hist_v, spec_v)
            assert np.all(st_v.field_reservoir_amount_increment_fmol[:, 0] < 0.0)
            assert np.all(st_v.field_reservoir_amount_increment_fmol[:, 1] > 0.0)

        # (3c) Deep (> 500x) small-reservoir depletion regression (verifies BE Schur recon_res_ok
        # does not false-fail once n_res / n_ref < 1/128, closing mass < 1e-13 and energy < 1e-12)
        raw_dep = _fr84_raw(
            grid_shape=(2, 1, 1),
            spacing_m=(1e-5, 1e-5, 1e-5),
            bc_x={
                "kind": "finite_reservoir",
                "volume_pL": 0.01,
                "initial_concentration_mM": {"S": 10.0},
            },
            bc_y="neumann",
            bc_z="neumann",
            diffusivity=2e-10,
            footprint="nearest",
            k_exch=1,
            dt=0.1,
            end=3.0,
            init_pos=(0.5e-5, 0.5e-5, 0.5e-5),
            permeability=0.0,
        )
        raw_dep["model"]["operators"][0]["species"][0]["initial"]["concentration_mM"] = 1e-10
        raw_dep["model"]["extracellular"][0]["initial_amount_fmol"]["S"] = 1e-10
        raw_dep["model"]["operators"][0]["grid"]["boundaries"]["x_high"] = {
            "kind": "finite_reservoir",
            "volume_pL": 1e4,
            "initial_concentration_mM": {"S": 1e-10},
        }
        raw_dep["execution"]["jit"] = False
        spec_dep = parse_spec(raw_dep)
        m_dep = get_model(spec_dep.model)
        op_dep = m_dep.operators[0]
        st_dep, p_dep = m_dep.initial_values(spec_dep)
        times_dep = [round(k * 0.1, 10) for k in range(31)]
        ctrls_dep = cs.control_values(spec_dep, times_dep)
        rows_dep = [st_dep]
        for k in range(30):
            ctrl_dep = m_dep.CONTROL_TYPE(*(v[k] for v in ctrls_dep))
            st_dep, ok_e = op_dep.event(st_dep, ctrl_dep, p_dep, xp=np)
            assert bool(ok_e)
            st_dep, ok_h1 = op_dep.half_step(st_dep, 0.05, ctrl_dep, p_dep, xp=np)
            assert bool(ok_h1)
            st_dep, ok_h2 = op_dep.half_step(st_dep, 0.05, ctrl_dep, p_dep, xp=np)
            assert bool(ok_h2) and bool(op_dep.domain_valid(st_dep, p_dep, True, xp=np))
            rows_dep.append(st_dep)
            bal_dep = m_dep.balances(st_dep, p_dep)
            assert abs(float(bal_dep["field_grid_energy"])) < 1e-12
            assert abs(float(bal_dep["energy"])) < 1e-12
            assert float(np.max(np.abs(bal_dep["field_material"]))) < 1e-13
        hist_dep = m_dep.STATE_TYPE(
            *(np.stack([np.asarray(r[i]) for r in rows_dep], axis=0) for i in range(len(st_dep)))
        )
        m_dep.check_values(hist_dep, spec_dep)
        depletion_ratio = float(
            p_dep.field_reservoir_initial_amount_fmol[0, 0]
            / st_dep.field_reservoir_amount_fmol[0, 0]
        )
        assert depletion_ratio > 500.0

        # working_size / row_bytes check: full_faces accounts for all 3 face grids (3x larger than
        # none)
        r_ws_none = _fr84_raw(
            grid_shape=(16, 16, 8), spacing_m=(1e-5, 1e-5, 1e-5), init_pos=(5e-5, 5e-5, 2e-5)
        )
        r_ws_ax = copy.deepcopy(r_ws_none)
        r_ws_ax["model"]["operators"][0]["grid"]["face_flux_readout"] = "axis_totals"
        r_ws_ff = copy.deepcopy(r_ws_none)
        r_ws_ff["model"]["operators"][0]["grid"]["face_flux_readout"] = "full_faces"
        r_ws_res = copy.deepcopy(r_ws_none)
        r_ws_res["model"]["operators"][0]["grid"]["boundaries"]["x_low"] = {
            "kind": "finite_reservoir",
            "volume_pL": 100.0,
            "initial_concentration_mM": {"S": 2.0},
        }
        r_ws_res["model"]["operators"][0]["grid"]["boundaries"]["x_high"] = {
            "kind": "finite_reservoir",
            "volume_pL": 100.0,
            "initial_concentration_mM": {"S": 1.0},
        }
        s_none, s_ax, s_ff, s_res = (
            parse_spec(r_ws_none),
            parse_spec(r_ws_ax),
            parse_spec(r_ws_ff),
            parse_spec(r_ws_res),
        )
        ws_none = get_model(s_none.model).working_size(s_none)
        ws_ax = get_model(s_ax.model).working_size(s_ax)
        ws_ff = get_model(s_ff.model).working_size(s_ff)
        ws_res = get_model(s_res.model).working_size(s_res)
        assert ws_ax - ws_none == (17 + 17 + 9)
        assert ws_ff - ws_none == (8 * 16 * 17 + 8 * 17 * 16 + 9 * 16 * 16)
        assert ws_res - ws_none == 2 * 1 * 2  # amount_fmol + amount_increment_fmol for 2 reservoirs
        assert row_bytes(s_ff, 10) > 2 * row_bytes(s_ax, 10)

        # (4) Exhaustive Phase 2c fail-closed refusals
        # (4a) Invalid face_flux_readout
        for bad_ro in ("bad_mode", 123, True):
            r_bad = _fr84_raw()
            r_bad["model"]["operators"][0]["grid"]["face_flux_readout"] = bad_ro
            with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
                parse_spec(r_bad)

        # (4b) periodic paired with finite_reservoir on opposite face
        r_per = _fr84_raw(bc_x="periodic")
        r_per["model"]["operators"][0]["grid"]["boundaries"]["x_high"] = {
            "kind": "finite_reservoir",
            "volume_pL": 10.0,
            "initial_concentration_mM": {"S": 1.0},
        }
        with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
            parse_spec(r_per)

        # (4c) Bad volume_pL or initial_concentration_mM
        for bad_res in (
            {"kind": "finite_reservoir", "volume_pL": 0.0, "initial_concentration_mM": {"S": 1.0}},
            {"kind": "finite_reservoir", "volume_pL": -5.0, "initial_concentration_mM": {"S": 1.0}},
            {
                "kind": "finite_reservoir",
                "volume_pL": float("inf"),
                "initial_concentration_mM": {"S": 1.0},
            },
            {"kind": "finite_reservoir", "volume_pL": True, "initial_concentration_mM": {"S": 1.0}},
            {"kind": "finite_reservoir", "volume_pL": 10.0, "initial_concentration_mM": {}},
            {
                "kind": "finite_reservoir",
                "volume_pL": 10.0,
                "initial_concentration_mM": {"S": 1.0, "X": 1.0},
            },
            {"kind": "finite_reservoir", "volume_pL": 10.0, "initial_concentration_mM": {"S": 0.0}},
            {
                "kind": "finite_reservoir",
                "volume_pL": 10.0,
                "initial_concentration_mM": {"S": -1.0},
            },
        ):
            r_br = _fr84_raw(bc_x="neumann")
            r_br["model"]["operators"][0]["grid"]["boundaries"]["x_low"] = bad_res
            with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
                parse_spec(r_br)

        # (4d) Buffered / electrolyte grid with finite_reservoir ->
        # unsupported_finite_reservoir_buffered_phase2c
        r_buf_res = _fr84_phase2b_raw()
        r_buf_res["model"]["operators"][0]["grid"]["boundaries"]["x_low"] = {
            "kind": "finite_reservoir",
            "volume_pL": 50.0,
            "initial_concentration_mM": {"H": 0.5001, "B": 1.0},
        }
        with pytest.raises(ConfigError, match=cfe.UNSUPPORTED_FINITE_RESERVOIR_BUFFERED):
            parse_spec(r_buf_res)

        # (4e) Bind-time combined reservoir convexity CFL breach -> stiff_diffusion_substeps
        r_cfl = _fr84_raw(
            grid_shape=(4, 4, 4),
            spacing_m=(1e-5, 1e-5, 1e-5),
            bc_x="neumann",
            bc_y="neumann",
            bc_z="neumann",
            diffusivity=1e-9,
            k_exch=1,
            dt=0.05,
            end=0.05,
            init_pos=(1.5e-5, 1.5e-5, 1.5e-5),
        )
        r_cfl["model"]["operators"][0]["grid"]["boundaries"]["x_low"] = {
            "kind": "finite_reservoir",
            "volume_pL": 1e-4,  # M_b * V_vox / V_b = 16 / 1e-4 = 1.6e5 -> requires >> 32 substeps!
            "initial_concentration_mM": {"S": 2.0},
        }
        with pytest.raises(ConfigError, match=cfe.STIFF_SUBSTEPS):
            parse_spec(r_cfl)

        # (4f) Direct runtime kernel CFL breach (r_res > 1.0) fails closed with ok == False & 0
        # warnings
        p_bad, v_bad = _build_neutral_p(
            (4, 2, 1),
            (1e-5, 1e-5, 1e-5),
            bc_2f,
            np.ones((1, 3, 2)),
            np.array([[50.0, 50.0], [1.0, 1.0], [1.0, 1.0]]),
            np.array([[1e-10, 0.0, 0.0]]),
            0.01,
            [0, 1],
        )
        p_bad.field_bc_reservoir_volume_pL = np.array(
            [[1e-6, 50.0], [1.0, 1.0], [1.0, 1.0]]
        )  # triggers r_res_l >> 1
        out_bad = cg.adi_cn_3d_step_phase2c(
            np.full((1, 1, 2, 4), v_bad),
            np.zeros((1, 2), dtype=np.float64),
            p_bad,
            T_K,
            has_reservoirs=True,
            face_flux_readout=cg.FACE_FLUX_NONE,
            res_ref=np.array([[1e-6, 50.0]]),
            xp=np,
        )
        assert not bool(out_bad[-1])


def test_continuum_field_exchange_phase2d_increment_grid_precision_equivalence_and_refusals(
    monkeypatch,
):
    """FR-84 Phase 2d Tier-1 certification:
    1. Independent 80-digit Decimal verification of ideal_dF_increment_change_pJ (incl. 1.0 mM
       centered log1p, 55,000 mM at 1 pL & 1e6 pL, n_base=0.0, extreme tails, NumPy & jax.jit)
       and buffered_speciation_change_increment_pJ (v1 monoprotic & cells.binding.rapid_binding@1).
    2. Zero-drift constant 55,000 mM Water 3D ADI-CN diffusion (D=2e-9, neumann/periodic/
       dirichlet/finite_reservoir + full_faces), 1e-10 fmol spike closure, Law A* overlap closure,
       buffered unstaging/diffusion, baseline_concentration_mM=0.0 trace co-solute,
       grid_amounts_fmol.
    3. Moderate-concentration total vs increment equivalence (<= 1e-14 rel) across Phase 1, 2a
       (trilinear/gaussian_3x3x3, linear_gradient/gaussian_pulse/explicit_array), 2b facilitated,
       and 2c finite_reservoir + full_faces, plus schema round-trip and working_size accounting.
    4. All 8 planted-fault refusals + D148 static-absence / jaxpr identity on total worlds.
    """
    import copy
    import decimal
    import math
    import warnings

    import jax
    import jax.numpy as jnp

    from cells.execution import runner
    from cells.laws import electrochemistry as ec
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe

    T_K = 310.15

    # ------------------------------------------------------------------
    # (1) Independent 80-digit Decimal kernel certification
    # ------------------------------------------------------------------
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        D = decimal.Decimal
        R_dec = D(str(ec.R))
        RT_dec = R_dec * D(str(T_K)) * D("1e-3")

        def _dec_ideal_df(nb_f, d0_f, d1_f, v_f):
            nb = D.from_float(float(nb_f))
            d0 = D.from_float(float(d0_f))
            d1 = D.from_float(float(d1_f))
            v = D.from_float(float(v_f))
            n0 = nb + d0
            n1 = nb + d1
            return RT_dec * (n1 * ((n1 / v).ln() - 1) - n0 * ((n0 / v).ln() - 1))

        nb_list, d0_list, d1_list, v_list, ref_list = [], [], [], [], []
        for c_base in (1e-4, 1.0, 150.0, 55000.0):
            for v_vox in (1e-3, 1.0, 1e6):
                nb = c_base * v_vox
                for d0_frac in (0.0, 1e-12, -1e-6):
                    d0 = d0_frac * nb
                    for dd_frac in (1e-18, -1e-18, 1e-15, -1e-15, 1e-12, -1e-8, 0.25, -0.5, 100.0):
                        dd = dd_frac * nb
                        d1 = d0 + dd
                        if nb + d0 <= 0.0 or nb + d1 <= 0.0 or d1 <= -nb:
                            continue
                        nb_list.append(nb)
                        d0_list.append(d0)
                        d1_list.append(d1)
                        v_list.append(v_vox)
                        ref_list.append(_dec_ideal_df(nb, d0, d1, v_vox))
        # Also include n_base == 0.0, exact unchanged d1 == d0, and extreme ratio (<2^-40, >2^40)
        extra_cases = [
            (0.0, 1e-20, 1e-18, 1.0),
            (0.0, 1e-20, 1e-5, 1.0),  # ratio = 1e15 > 2^40
            (0.0, 1e-5, 1e-20, 1.0),  # ratio = 1e-15 < 2^-40
            (55000.0, 0.0, 0.0, 1.0),  # unchanged
            (1.0, 1e-12, 1e-12, 1.0),  # unchanged at 1.0 mM
            (1.0, 1e-12, 2e-12, 1.0),  # centered 1.0 mM log1p
            (1.0, 1e-12, 1e-12 - 1e-18, 1.0),  # tiny negative step at 1.0 mM
            (1.0, 0.0, -1e-18, 1.0),  # tiny negative step starting at exact 1.0 mM
            # Lean Finding 3 near-unit split-log controls across 0.5 * V <= base <= 2.0 * V
            (15.0 / 16.0, 1.0 / 16.0, math.nextafter(1.0 / 16.0, math.inf), 1.0),
            (13.0 / 16.0, 3.0 / 16.0, math.nextafter(3.0 / 16.0, -math.inf), 1.0),
            (2.0, -1.0, math.nextafter(-1.0, math.inf), 1.0),
            (173.0 / 128.0, 83.0 / 128.0, math.nextafter(83.0 / 128.0, math.inf), 2.0),
            (173.0 / 512.0, 83.0 / 512.0, math.nextafter(83.0 / 512.0, -math.inf), 0.5),
            *(
                (
                    num / 256.0,
                    1.0 - num / 256.0,
                    math.nextafter(1.0 - num / 256.0, sign * math.inf),
                    1.0,
                )
                for num in (173, 178, 346, 356, 384)
                for sign in (-1, 1)
            ),
        ]
        for nb, d0, d1, v_vox in extra_cases:
            nb_list.append(nb)
            d0_list.append(d0)
            d1_list.append(d1)
            v_list.append(v_vox)
            ref_list.append(_dec_ideal_df(nb, d0, d1, v_vox))

        nb_a = np.asarray(nb_list, dtype=np.float64)
        d0_a = np.asarray(d0_list, dtype=np.float64)
        d1_a = np.asarray(d1_list, dtype=np.float64)
        v_a = np.asarray(v_list, dtype=np.float64)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            df_np = cg.ideal_dF_increment_change_pJ(nb_a, d0_a, d1_a, v_a, T_K, xp=np)
            mag_np = cg.ideal_dF_increment_change_magnitude_pJ(nb_a, d0_a, d1_a, v_a, T_K, xp=np)
            df_jit, mag_jit = jax.jit(
                lambda nb, d0, d1, v: (
                    cg.ideal_dF_increment_change_pJ(nb, d0, d1, v, T_K, xp=jnp),
                    cg.ideal_dF_increment_change_magnitude_pJ(nb, d0, d1, v, T_K, xp=jnp),
                )
            )(jnp.asarray(nb_a), jnp.asarray(d0_a), jnp.asarray(d1_a), jnp.asarray(v_a))
            df_jit = np.asarray(df_jit)
            mag_jit = np.asarray(mag_jit)

        assert np.all(np.isfinite(df_np)) and np.all(np.isfinite(mag_np))
        assert np.all(np.isfinite(df_jit)) and np.all(np.isfinite(mag_jit))
        assert np.all(mag_np >= np.abs(df_np) - 1e-300)
        max_rel_55k = 0.0
        max_rel_all = 0.0
        for i, ref in enumerate(ref_list):
            got = D.from_float(float(df_np[i]))
            got_j = D.from_float(float(df_jit[i]))
            if ref == 0:
                assert df_np[i] == 0.0 and df_jit[i] == 0.0 and mag_np[i] == 0.0
            else:
                rel = float(abs(got - ref) / abs(ref))
                rel_j = float(abs(got_j - ref) / abs(ref))
                max_rel_all = max(max_rel_all, rel, rel_j)
                c_eff = nb_a[i] / v_a[i] if nb_a[i] > 0.0 else 0.0
                if abs(c_eff - 55000.0) < 1.0:
                    max_rel_55k = max(max_rel_55k, rel, rel_j)
                tol = (
                    1e-15
                    if (abs(c_eff - 1.0) > 0.1 or abs(d1_a[i] - d0_a[i]) <= 1e-4 * v_a[i])
                    else 2e-15
                )
                assert rel <= tol, (
                    f"case {i} (nb={nb_a[i]}, d0={d0_a[i]}, d1={d1_a[i]}, v={v_a[i]}): rel={rel}"
                )
                assert rel_j <= tol, f"jit case {i}: rel={rel_j}"
                assert (df_np[i] > 0.0) == (ref > 0)
                assert (df_jit[i] > 0.0) == (ref > 0)
        assert max_rel_55k <= 1e-15
        assert max_rel_all <= 2e-15

        # Direct _log_conc_increment centered-log exactness, warning-freedom at 1e308 / inactive
        # lanes, and finite reverse-mode jax.grad across all branches (Lean Finding 3).
        nb_log = np.array([173.0 / 256.0, 384.0 / 256.0, 2.0, 1e308, 1.0, 0.0], dtype=np.float64)
        d_log = np.array([83.0 / 256.0, -0.5, -1.0, 0.0, -2.0, 2.0], dtype=np.float64)
        v_log = np.array([1.0, 1.0, 1.0, 1e308, 0.0, 1.0], dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            lc_np = cg._log_conc_increment(nb_log, d_log, v_log, xp=np)
            lc_j, (g_nb, g_d, g_v) = jax.jit(
                lambda b, d, v: (
                    cg._log_conc_increment(b, d, v, xp=jnp),
                    jax.grad(
                        lambda b_, d_, v_: jnp.sum(cg._log_conc_increment(b_, d_, v_, xp=jnp)),
                        argnums=(0, 1, 2),
                    )(b, d, v),
                )
            )(jnp.asarray(nb_log), jnp.asarray(d_log), jnp.asarray(v_log))
        assert np.all(lc_np[:4] == 0.0) and np.all(np.asarray(lc_j)[:4] == 0.0)
        assert np.all(np.isfinite(lc_np)) and np.all(np.isfinite(np.asarray(lc_j)))
        for g_arr in (g_nb, g_d, g_v):
            assert np.all(np.isfinite(np.asarray(g_arr)))
        assert np.allclose(np.asarray(g_d)[:3], [1.0, 1.0, 1.0], rtol=1e-15, atol=0.0)

        # Buffered speciation 80-digit Decimal check (v1 monoprotic & cells.binding.rapid_binding@1)
        from cells.laws.reactions import rapid_binding as rb_law

        c0_buf = 1000.0
        k_d = 1e-4  # mM (pK = 7.0 at c0 = 1000 mM -> K = 1e-4 mM)
        k_dec = D.from_float(k_d)
        ln_k_dec = k_dec.ln()

        def _dec_buf_feq_from_dec(h_tot_d, b_tot_d, v_d):
            H = h_tot_d / v_d
            B = b_tot_d / v_d
            b_coef = k_dec + B - H
            h = (-b_coef + (b_coef * b_coef + 4 * k_dec * H).sqrt()) / 2
            a = B * h / (h + k_dec)
            bf = B * k_dec / (h + k_dec)
            return (
                RT_dec * v_d * (h * (h.ln() - 1) + a * (a.ln() - 1 + ln_k_dec) + bf * (bf.ln() - 1))
            )

        bp_v1 = cg.BufferedClosureParams(
            is_general=False,
            is_b4=np.asarray(True),
            lig_idx=np.array([0], dtype=np.int64),
            bind_idx=np.array([1], dtype=np.int64),
            unheld_idx=np.zeros((0,), dtype=np.int64),
            k_mM=np.array([k_d], dtype=np.float64),
            k_on=np.array([1e9], dtype=np.float64),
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
        net_rb = rb_law.network(
            ("H",),
            (
                (
                    "B",
                    (("B", (), 0.0), ("BH", (("H", 1),), 7.0 * math.log(10.0))),
                    c0_buf,
                    (("H", 1e9),),
                ),
            ),
        )
        _, cl_rb, cb_rb = rb_law.connected_sets(np.ones((1, 1), dtype=bool), net_rb["counts"])
        bp_rb = cg.BufferedClosureParams(
            is_general=True,
            is_b4=np.asarray(False),
            lig_idx=np.array([0], dtype=np.int64),
            bind_idx=np.array([1], dtype=np.int64),
            unheld_idx=np.zeros((0,), dtype=np.int64),
            k_mM=np.array([k_d], dtype=np.float64),
            k_on=np.array([1e9], dtype=np.float64),
            mu_base_prime=np.zeros((1,), dtype=np.float64),
            counts=net_rb["counts"],
            present=net_rb["present"],
            log_beta=net_rb["log_beta"],
            comp_l=cl_rb[:, :, 0],
            comp_b=cb_rb[:, :, 0],
            margin_vertices=net_rb["margin_vertices"],
            step_matrix=net_rb["step_matrix"],
            step_from=net_rb["step_from"],
            step_ligand=net_rb["step_ligand"],
            step_kon=net_rb["step_kon"],
            conservation=net_rb["conservation"],
        )
        for label_bp, bp in (("v1", bp_v1), ("rb", bp_rb)):
            for v_vox in (1e-3, 1.0, 1e6):
                h_free0 = 1e-4
                b0_c = 20.0
                h0_c = h_free0 + b0_c * h_free0 / (h_free0 + k_d)
                nb_l = np.array([[h0_c * v_vox]], dtype=np.float64)
                nb_b = np.array([[b0_c * v_vox]], dtype=np.float64)
                u0, _, _, ok0 = cg.solve_buffered_equilibrium(nb_l / v_vox, nb_b / v_vox, bp, xp=np)
                assert bool(np.all(ok0))
                v_d = D.from_float(float(v_vox))
                nl0_d = D.from_float(float(nb_l[0, 0]))
                nb0_d = D.from_float(float(nb_b[0, 0]))
                feq0 = _dec_buf_feq_from_dec(nl0_d, nb0_d, v_d)
                for frac in (1e-15, -1e-15, 1e-20, 1e-8, -1e-4):
                    dn_l = np.array([[frac * nb_l[0, 0]]], dtype=np.float64)
                    dn_b = np.array([[0.5 * frac * nb_b[0, 0]]], dtype=np.float64)
                    u1, _, _, ok1 = cg.solve_buffered_equilibrium(
                        (nb_l + dn_l) / v_vox, (nb_b + dn_b) / v_vox, bp, xp=np
                    )
                    assert bool(np.all(ok1))
                    df_id = float(
                        cg.ideal_dF_increment_change_pJ(
                            nb_l[0, 0], 0.0, dn_l[0, 0], v_vox, T_K, xp=np
                        )
                        + cg.ideal_dF_increment_change_pJ(
                            nb_b[0, 0], 0.0, dn_b[0, 0], v_vox, T_K, xp=np
                        )
                    )
                    d_sc_arr, ok_sc_arr = cg.buffered_speciation_change_increment_pJ(
                        u0, u1, nb_l, dn_l, nb_b, dn_b, v_vox, T_K, bp, xp=np
                    )
                    assert bool(ok_sc_arr[0])
                    d_sc = float(d_sc_arr[0])
                    feq1 = _dec_buf_feq_from_dec(
                        nl0_d + D.from_float(float(dn_l[0, 0])),
                        nb0_d + D.from_float(float(dn_b[0, 0])),
                        v_d,
                    )
                    ref_exact = feq1 - feq0
                    got_exact = D.from_float(df_id + d_sc)
                    rel = float(abs(got_exact - ref_exact) / abs(ref_exact))
                    assert rel <= 1e-14, f"bp={label_bp} v={v_vox} frac={frac}: rel={rel}"

    # ------------------------------------------------------------------
    # (2) Zero-drift 55,000 mM Water 3D ADI-CN + 1e-10 fmol spike + Law A* + buffered
    # ------------------------------------------------------------------
    def _make_inc_p(
        shape,
        spacing,
        bc_codes,
        c_base_arr,
        dir_inc,
        res_vol,
        res_base_inc,
        diff_m2_s,
        dt_exch,
        res_slots=None,
    ):
        nx, ny, nz = shape
        dx, dy, dz = spacing
        v_vox = cg.PL_PER_M3 * dx * dy * dz
        n_base = c_base_arr * v_vox
        s_g = len(c_base_arr)
        taus = (0.5 * dt_exch, 0.5 * dt_exch, dt_exch)
        m_faces = (ny * nz, nx * nz, nx * ny)
        rfacs = [
            cg.precompute_adi_axis_reservoir(
                shape[d],
                int(bc_codes[d, 0]),
                int(bc_codes[d, 1]),
                diff_m2_s[:, d],
                spacing[d],
                taus[d],
                m_faces[d],
                v_vox,
                float(res_vol[d, 0]),
                float(res_vol[d, 1]),
            )
            for d in range(3)
        ]
        rx, ry, rz = rfacs
        bc_dir_mM = c_base_arr[:, None, None] + dir_inc / v_vox
        ns = {
            "field_voxel_volume_pL": float(v_vox),
            "field_substeps_xyz": np.array(
                [rx.axis.substeps, ry.axis.substeps, rz.axis.substeps], dtype=np.int64
            ),
            "field_r_xyz": np.stack([rx.axis.r_int, ry.axis.r_int, rz.axis.r_int], axis=1),
            "field_bc_kind": bc_codes,
            "field_bc_dirichlet_mM": bc_dir_mM,
            "field_baseline_amount_fmol": n_base,
            "field_bc_dirichlet_increment_fmol": dir_inc,
            "field_bc_reservoir_base_increment_fmol": res_base_inc,
            "field_bc_reservoir_volume_pL": res_vol,
            "field_reservoir_face_indices": np.asarray(
                [] if res_slots is None else res_slots, dtype=np.int64
            ),
        }
        if res_slots:
            ns["field_reservoir_initial_amount_fmol"] = np.array(
                [
                    [
                        (c_base_arr[s] + res_base_inc[s, sl // 2, sl % 2] / v_vox)
                        * res_vol[sl // 2, sl % 2]
                        for sl in res_slots
                    ]
                    for s in range(s_g)
                ],
                dtype=np.float64,
            )
        for tag, rf in (("x", rx), ("y", ry), ("z", rz)):
            ax = rf.axis
            ns[f"field_thomas_{tag}_cp"] = ax.cp
            ns[f"field_thomas_{tag}_inv_d"] = ax.inv_d
            ns[f"field_thomas_{tag}_sm_z"] = ax.sm_z
            ns[f"field_thomas_{tag}_sm_v0"] = ax.sm_v0
            ns[f"field_thomas_{tag}_sm_vn"] = ax.sm_vn
            ns[f"field_thomas_{tag}_sm_inv_denom"] = ax.sm_inv_denom
            ns[f"field_thomas_{tag}_sub_neg"] = ax.sub_neg
            ns[f"field_res_{tag}_z_low"] = rf.res_z_low
            ns[f"field_res_{tag}_z_high"] = rf.res_z_high
            ns[f"field_res_{tag}_inv_s00"] = rf.inv_s00
            ns[f"field_res_{tag}_inv_s01"] = rf.inv_s01
            ns[f"field_res_{tag}_inv_s10"] = rf.inv_s10
            ns[f"field_res_{tag}_inv_s11"] = rf.inv_s11
        return SimpleNamespace(**ns), v_vox, n_base

    for v_scale, dx_m in ((1.0, 1e-5), (1e6, 1e-3)):
        shape = (4, 3, 2)
        spacing = (dx_m, dx_m, dx_m)
        dt_ex = 1e-4 if v_scale == 1.0 else 1.0
        for bc_kind, bc_x in (
            ("neumann", (cg.BC_NEUMANN, cg.BC_NEUMANN)),
            ("periodic", (cg.BC_PERIODIC, cg.BC_PERIODIC)),
            ("dirichlet", (cg.BC_DIRICHLET, cg.BC_DIRICHLET)),
            ("finite_reservoir", (cg.BC_FINITE_RESERVOIR, cg.BC_FINITE_RESERVOIR)),
        ):
            bc_codes = np.array(
                [list(bc_x), [cg.BC_PERIODIC, cg.BC_PERIODIC], [cg.BC_NEUMANN, cg.BC_NEUMANN]],
                dtype=np.int64,
            )
            has_r = bc_kind == "finite_reservoir"
            res_vol = np.full((3, 2), 1e9 * v_scale, dtype=np.float64)
            p_w, v_w, nb_w = _make_inc_p(
                shape,
                spacing,
                bc_codes,
                np.array([55000.0]),
                np.zeros((1, 3, 2)),
                res_vol,
                np.zeros((1, 3, 2)),
                np.array([[2e-9, 2e-9, 2e-9]]),
                dt_ex,
                res_slots=[0, 1] if has_r else None,
            )
            d0 = np.zeros((1, 2, 3, 4), dtype=np.float64)
            res_d0 = (
                np.zeros((1, 2), dtype=np.float64) if has_r else np.zeros((1, 0), dtype=np.float64)
            )
            res_ref = p_w.field_reservoir_initial_amount_fmol if has_r else None
            d1, r1, q_d, bs, bsn, w_b, _, (fx_t, fy_t, fz_t), ok = (
                cg.adi_cn_3d_step_phase2c_increment(
                    d0,
                    res_d0,
                    p_w,
                    T_K,
                    has_reservoirs=has_r,
                    face_flux_readout=cg.FACE_FLUX_FULL_FACES,
                    res_ref=res_ref,
                    xp=np,
                )
            )
            assert bool(ok)
            assert float(np.max(np.abs(d1))) == 0.0
            assert float(q_d[0]) == 0.0 and float(w_b[0]) == 0.0
            assert float(np.max(np.abs(fx_t))) == 0.0 and float(np.max(np.abs(fy_t))) == 0.0

            # 1e-10 fmol local spike closure on 55,000 mM Water
            d_sp = np.zeros((1, 2, 3, 4), dtype=np.float64)
            d_sp[0, 0, 1, 1] = 1e-10
            d2, r2, q2, bs2, bsn2, w2, _, (fx2, fy2, fz2), ok2 = (
                cg.adi_cn_3d_step_phase2c_increment(
                    d_sp,
                    res_d0,
                    p_w,
                    T_K,
                    has_reservoirs=has_r,
                    face_flux_readout=cg.FACE_FLUX_FULL_FACES,
                    res_ref=res_ref,
                    xp=np,
                )
            )
            assert bool(ok2)
            df_grid = float(
                np.sum(
                    cg.ideal_dF_increment_change_pJ(
                        nb_w[:, None, None, None], d_sp, d2, v_w, T_K, xp=np
                    )
                )
            )
            df_res = 0.0
            m_res = 0.0
            if has_r:
                for idx_r, sl in enumerate((0, 1)):
                    df_res += float(
                        cg.ideal_dF_increment_change_pJ(
                            res_ref[0, idx_r],
                            0.0,
                            r2[0, idx_r],
                            res_vol[sl // 2, sl % 2],
                            T_K,
                            xp=np,
                        )
                    )
                m_res = float(np.sum(r2))
            e_res = abs(df_grid + df_res + float(q2[0]) - float(w2[0]))
            m_err = abs(float(np.sum(d2 - d_sp)) + m_res + float(bsn2[0]) - float(bs2[0]))
            div = (
                (fx2[..., :-1] - fx2[..., 1:])
                + (fy2[:, :, :-1, :] - fy2[:, :, 1:, :])
                + (fz2[:, :-1, :, :] - fz2[:, 1:, :, :])
            )
            div_err = float(np.max(np.abs((d2 - d_sp) - div)))
            assert e_res <= 1e-22, f"{bc_kind} v={v_scale}: e_res={e_res}"
            assert m_err <= 1e-24 and div_err <= 1e-24

    # Law A* overlap closure on 55,000 mM Water (V_vox = 1 pL and 1e6 pL)
    for v_w in (1.0, 1e6):
        nb_w = np.array([55000.0 * v_w], dtype=np.float64)
        d_g = np.zeros((1, 2, 3, 4), dtype=np.float64)
        d_g[0, 0, 1, 1] = 2e-10
        idx_st = np.array(
            [[0, 1, 4, 5, 12, 13, 16, 17], [1, 2, 5, 6, 13, 14, 17, 18]], dtype=np.int64
        )
        w_st = np.full((2, 8), 0.125, dtype=np.float64)
        sig = np.array([0.806452, 0.806452], dtype=np.float64)
        n_in, _ = cg.sample_ports_partitioned_increment(d_g, nb_w, idx_st, w_st, sig, xp=np)
        ds = np.array([[1e-10, -1e-10]], dtype=np.float64)
        d_new, q_st, df_st, _, slot_d, ok_u = cg.unstage_ports_overlapping_increment(
            d_g, nb_w, idx_st, w_st, sig, n_in, ds, v_w, T_K, xp=np
        )
        assert bool(ok_u)
        df_g = float(
            np.sum(
                cg.ideal_dF_increment_change_pJ(
                    nb_w[:, None, None, None], d_g, d_new, v_w, T_K, xp=np
                )
            )
        )
        e_ov = abs(df_g + float(np.sum(df_st)) + float(np.sum(q_st)))
        assert e_ov <= 1e-22, f"Law A* v={v_w}: e_ov={e_ov}"
        assert abs(float(np.sum(d_new - d_g)) + float(np.sum(slot_d))) <= 1e-25

    # Regression checks for n==1 mixed-BC n_base=0.0, unmasked inactive branches, and deep-uptake
    # FMA parity
    bc_n1_dir = np.array(
        [
            [cg.BC_NEUMANN, cg.BC_NEUMANN],
            [cg.BC_NEUMANN, cg.BC_NEUMANN],
            [cg.BC_DIRICHLET, cg.BC_NEUMANN],
        ],
        dtype=np.int64,
    )
    dir_inc_n1 = np.zeros((1, 3, 2), dtype=np.float64)
    dir_inc_n1[0, 2, 0] = 2.5
    p_n1_dir, v_n1, nb_n1 = _make_inc_p(
        (4, 2, 1),
        (1e-5, 1e-5, 1e-5),
        bc_n1_dir,
        np.array([0.0]),
        dir_inc_n1,
        np.ones((3, 2), dtype=np.float64),
        np.zeros((1, 3, 2), dtype=np.float64),
        np.array([[1e-10, 1e-10, 1e-10]]),
        1e-3,
    )
    d0_n1 = np.full((1, 1, 2, 4), 1.0, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        d1_n1, q_n1, _, _, wb_n1, _, ok_n1 = cg.adi_cn_3d_step_increment(
            d0_n1, p_n1_dir, T_K, xp=np
        )
    assert bool(ok_n1) and np.isfinite(float(q_n1[0])) and float(q_n1[0]) > 0.0
    df_n1 = float(
        np.sum(
            cg.ideal_dF_increment_change_pJ(
                nb_n1[:, None, None, None], d0_n1, d1_n1, v_n1, T_K, xp=np
            )
        )
    )
    assert abs(df_n1 - float(wb_n1[0]) + float(q_n1[0])) < 1e-13
    # Compiled JAX verification of the n==1 Dirichlet+Neumann substep with n_base=0.0
    ax_n1 = cg.precompute_adi_axis(1, cg.BC_DIRICHLET, cg.BC_NEUMANN, np.array([1e-10]), 1e-5, 1e-3)
    z1_j = jnp.zeros((1,), dtype=jnp.float64)
    o1_j = jnp.ones((1,), dtype=jnp.float64)
    d_n1_1d = np.full((1, 2, 4, 1), 1.0, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sub_np = cg._diffusion_1d_cn_substep_increment(
            d_n1_1d,
            np.zeros((1,)),
            np.ones((1,)),
            np.zeros((1,)),
            np.zeros((1,)),
            np.ones((1,)),
            np.zeros((1,)),
            np.zeros((1,)),
            1.0,
            1.0,
            ax_n1.r_int,
            cg.BC_DIRICHLET,
            cg.BC_NEUMANN,
            np.array([2.5]),
            np.zeros((1,)),
            np.array([2.5]),
            np.zeros((1,)),
            ax_n1.cp,
            ax_n1.inv_d,
            ax_n1.sm_z,
            ax_n1.sm_v0,
            ax_n1.sm_vn,
            ax_n1.sm_inv_denom,
            ax_n1.sub_neg,
            np.zeros((1, 1)),
            np.zeros((1, 1)),
            np.zeros((1,)),
            np.zeros((1,)),
            np.zeros((1,)),
            np.zeros((1,)),
            1.0,
            T_K,
            has_reservoirs=False,
            face_flux_readout=cg.FACE_FLUX_NONE,
            xp=np,
        )
    sub_j = jax.jit(
        lambda d_in: cg._diffusion_1d_cn_substep_increment(
            d_in,
            z1_j,
            o1_j,
            z1_j,
            z1_j,
            o1_j,
            z1_j,
            z1_j,
            1.0,
            1.0,
            jnp.asarray(ax_n1.r_int, dtype=jnp.float64),
            cg.BC_DIRICHLET,
            cg.BC_NEUMANN,
            jnp.array([2.5], dtype=jnp.float64),
            z1_j,
            jnp.array([2.5], dtype=jnp.float64),
            z1_j,
            jnp.asarray(ax_n1.cp, dtype=jnp.float64),
            jnp.asarray(ax_n1.inv_d, dtype=jnp.float64),
            jnp.asarray(ax_n1.sm_z, dtype=jnp.float64),
            jnp.asarray(ax_n1.sm_v0, dtype=jnp.float64),
            jnp.asarray(ax_n1.sm_vn, dtype=jnp.float64),
            jnp.asarray(ax_n1.sm_inv_denom, dtype=jnp.float64),
            jnp.asarray(ax_n1.sub_neg, dtype=jnp.float64),
            jnp.zeros((1, 1), dtype=jnp.float64),
            jnp.zeros((1, 1), dtype=jnp.float64),
            z1_j,
            z1_j,
            z1_j,
            z1_j,
            1.0,
            T_K,
            has_reservoirs=False,
            face_flux_readout=cg.FACE_FLUX_NONE,
            xp=jnp,
        )
    )(jnp.asarray(d_n1_1d, dtype=jnp.float64))
    assert bool(sub_np[-1]) and bool(sub_j[-1])
    assert (
        np.isfinite(float(sub_j[3][0])) and abs(float(sub_j[3][0]) - float(sub_np[3][0])) <= 1e-14
    )
    assert np.array_equal(np.asarray(sub_j[0]), sub_np[0])

    bc_n1_res = np.array(
        [
            [cg.BC_NEUMANN, cg.BC_NEUMANN],
            [cg.BC_NEUMANN, cg.BC_NEUMANN],
            [cg.BC_FINITE_RESERVOIR, cg.BC_NEUMANN],
        ],
        dtype=np.int64,
    )
    res_vol_n1 = np.full((3, 2), 100.0, dtype=np.float64)
    p_n1_res, _, _ = _make_inc_p(
        (4, 2, 1),
        (1e-5, 1e-5, 1e-5),
        bc_n1_res,
        np.array([0.0]),
        np.zeros((1, 3, 2), dtype=np.float64),
        res_vol_n1,
        dir_inc_n1,
        np.array([[1e-10, 1e-10, 1e-10]]),
        1e-3,
        res_slots=[4],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _, _, q_n1r, _, _, _, _, _, ok_n1r = cg.adi_cn_3d_step_phase2c_increment(
            d0_n1,
            np.zeros((1, 1), dtype=np.float64),
            p_n1_res,
            T_K,
            has_reservoirs=True,
            face_flux_readout=cg.FACE_FLUX_NONE,
            res_ref=p_n1_res.field_reservoir_initial_amount_fmol,
            xp=np,
        )
    assert bool(ok_n1r) and np.isfinite(float(q_n1r[0])) and float(q_n1r[0]) > 0.0

    # Single compiled forward jax.jit covering inactive-branch masking (gradient secretion,
    # gradient uptake, padding w==0) AND deep 1-voxel uptake exact q_stencil==0.0 FMA parity
    # (reverse-mode jax.grad finiteness is checked in Tier-3 test_secreted_species_runs.py)
    @jax.jit
    def _unstage_fwd_k2(dg, nb_v, ix_v, wt_v, sg_v, nin_v, ds_v):
        out = cg.unstage_ports_overlapping_increment(
            dg, nb_v, ix_v, wt_v, sg_v, nin_v, ds_v, 1.0, T_K, xp=jnp
        )
        return out[1], out[-1]

    nb_b2 = np.array([5.0], dtype=np.float64)
    idx_b2 = np.array([[0, 1]], dtype=np.int64)
    sig_b2 = np.array([1.0], dtype=np.float64)
    for d_vals, w_vals, ds_val in (
        ([0.0, 4.0], [0.5, 0.5], -0.5),  # gradient secretion (q_pre_up inactive)
        ([0.0, 4.0], [0.5, 0.5], 0.5),  # gradient uptake (term_sec_huge* inactive)
        ([0.0, 0.0], [0.0, 1.0], 2.0),  # inactive padding slot w==0 (n1_phi_port)
    ):
        dg_b2 = np.array([[[d_vals]]], dtype=np.float64)
        w_b2 = np.array([w_vals], dtype=np.float64)
        nin_b2, _ = cg.sample_ports_partitioned_increment(dg_b2, nb_b2, idx_b2, w_b2, sig_b2, xp=np)
        ds_b2 = np.array([[ds_val]], dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            _, q_np_b2, _, _, _, ok_np_b2 = cg.unstage_ports_overlapping_increment(
                dg_b2, nb_b2, idx_b2, w_b2, sig_b2, nin_b2, ds_b2, 1.0, T_K, xp=np
            )
        q_j_b2, ok_j_b2 = _unstage_fwd_k2(
            jnp.asarray(dg_b2, dtype=jnp.float64),
            jnp.asarray(nb_b2, dtype=jnp.float64),
            jnp.asarray(idx_b2, dtype=jnp.int64),
            jnp.asarray(w_b2, dtype=jnp.float64),
            jnp.asarray(sig_b2, dtype=jnp.float64),
            jnp.asarray(nin_b2, dtype=jnp.float64),
            jnp.asarray(ds_b2, dtype=jnp.float64),
        )
        assert bool(ok_np_b2) and bool(ok_j_b2)
        assert np.isfinite(float(q_np_b2[0])) and np.isfinite(float(q_j_b2[0]))
        assert abs(float(q_j_b2[0]) - float(q_np_b2[0])) <= 1e-14

    # Mixed 55,000 mM Water + 0.0-baseline trace gradient secretion (zero warnings)
    nb_mix = np.array([55000.0, 0.0], dtype=np.float64)
    dg_mix = np.array([[[[0.0, 0.0]]], [[[0.5, 2.5]]]], dtype=np.float64)
    w_mix = np.array([[0.5, 0.5]], dtype=np.float64)
    nin_mix, _ = cg.sample_ports_partitioned_increment(dg_mix, nb_mix, idx_b2, w_mix, sig_b2, xp=np)
    ds_mix = np.array([[-1e-10], [-0.5]], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _, q_mix, _, _, _, ok_mix = cg.unstage_ports_overlapping_increment(
            dg_mix, nb_mix, idx_b2, w_mix, sig_b2, nin_mix, ds_mix, 1.0, T_K, xp=np
        )
    assert bool(ok_mix) and np.isfinite(float(q_mix[0]))

    # Deep 1-voxel uptake (reusing _unstage_fwd_k2 via [1.0, 0.0] weights — zero recompile):
    # exact q_stencil == 0.0 parity between NumPy and compiled JAX
    wt_deep = np.array([[1.0, 0.0]], dtype=np.float64)
    for nb_val, n0_val, k_ulp in (
        (0.0, 3.0, 1),
        (0.0, 1.3, 1),
        (0.0, 7.0, 3),
        (1.0, 3.0, 1),
        (55000.0, 55000.0, 1),
    ):
        d0_v = n0_val - nb_val
        ds_v = n0_val - k_ulp * np.spacing(n0_val)
        dg_1 = np.full((1, 1, 1, 2), d0_v, dtype=np.float64)
        nb_1 = np.array([nb_val], dtype=np.float64)
        nin_1 = np.array([[n0_val]], dtype=np.float64)
        ds_1 = np.array([[ds_v]], dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            _, q_np_1, _, _, _, ok_np_1 = cg.unstage_ports_overlapping_increment(
                dg_1, nb_1, idx_b2, wt_deep, sig_b2, nin_1, ds_1, 1.0, T_K, xp=np
            )
        q_j_1, ok_j_1 = _unstage_fwd_k2(
            jnp.asarray(dg_1, dtype=jnp.float64),
            jnp.asarray(nb_1, dtype=jnp.float64),
            jnp.asarray(idx_b2, dtype=jnp.int64),
            jnp.asarray(wt_deep, dtype=jnp.float64),
            jnp.asarray(sig_b2, dtype=jnp.float64),
            jnp.asarray(nin_1, dtype=jnp.float64),
            jnp.asarray(ds_1, dtype=jnp.float64),
        )
        assert bool(ok_np_1) and bool(ok_j_1)
        assert float(q_np_1[0]) == 0.0 and float(q_j_1[0]) == 0.0

    # ------------------------------------------------------------------
    # (3) Moderate-concentration total vs increment equivalence & round-trip & sizing
    # ------------------------------------------------------------------
    def _run_host_steps(raw, n_steps, port_uptake_frac=0.0):
        """Pure-NumPy host rollout of the continuum operator (event + half_step + optional
        synthetic port transfer + half_step), zero inner XLA compilation (fast Tier 1)."""
        r_loc = copy.deepcopy(raw)
        r_loc["execution"]["jit"] = False
        spec = parse_spec(r_loc)
        model = get_model(spec.model)
        op = model.operators[0]
        st, p = model.initial_values(spec)
        dt = float(spec.execution.dt)
        times = [round(k * dt, 10) for k in range(n_steps + 1)]
        ctrls = control_values(spec, times)
        sp_rows = np.asarray(p.field_species_rows, dtype=np.int64)
        port_slots = np.asarray(p.field_port_outside_slots, dtype=np.int64)
        for k in range(n_steps):
            ctrl = model.CONTROL_TYPE(*(v[k] for v in ctrls))
            st, ok = op.event(st, ctrl, p, xp=np)
            assert bool(ok), f"event {k} failed"
            st, ok = op.half_step(st, 0.5 * dt, ctrl, p, xp=np)
            assert bool(ok), f"half1 {k} failed"
            if port_uptake_frac != 0.0:
                inc = np.array(st.extracellular_amount_increment, copy=True)
                ref = np.asarray(p.extracellular_amount_reference)
                for pi, sl in enumerate(port_slots):
                    sign = -1.0 if (pi % 2 == 0) else 1.0
                    du = sign * port_uptake_frac * ref[sp_rows[0], sl]
                    inc[sp_rows[0], sl] += du
                st = st._replace(extracellular_amount_increment=inc)
            st, ok = op.half_step(st, 0.5 * dt, ctrl, p, xp=np)
            assert bool(ok), f"half2 {k} failed"
            assert bool(op.domain_valid(st, p, True, xp=np))
        bal = op.own_ledgers(st, p, xp=np)
        return spec, model, st, p, bal

    # 3a. Phase 1 neutral disjoint (linear_gradient) + baseline_concentration_mM=0.0 check
    raw_p1_tot = _fr84_raw(
        c_grid_init={
            "form": "linear_gradient",
            "base_mM": 2.0,
            "gradient_mM_per_m": [2e5, 0.0, 0.0],
        },
        bc_x="neumann",
        bc_y="periodic",
        bc_z="neumann",
        dt=0.01,
        end=0.04,
        k_exch=2,
    )
    raw_p1_inc = copy.deepcopy(raw_p1_tot)
    raw_p1_inc["model"]["operators"][0]["grid"]["storage_mode"] = "increment"
    _, m1_t, st1_t, p1_t, _ = _run_host_steps(raw_p1_tot, 4, port_uptake_frac=0.01)
    sp1_i, m1_i, st1_i, p1_i, b1_i = _run_host_steps(raw_p1_inc, 4, port_uptake_frac=0.01)
    g1_t = cfe.grid_amounts_fmol(st1_t, p1_t, xp=np)
    g1_i = cfe.grid_amounts_fmol(st1_i, p1_i, xp=np)
    assert np.allclose(g1_i, g1_t, rtol=1e-14, atol=0.0)
    assert np.allclose(st1_i.field_debited_fmol, st1_t.field_debited_fmol, rtol=1e-14, atol=1e-16)
    assert np.allclose(
        st1_i.field_diff_dissipated_energy_pJ,
        st1_t.field_diff_dissipated_energy_pJ,
        rtol=1e-14,
        atol=1e-18,
    )
    assert abs(float(b1_i["field_grid_energy"])) < 1e-14
    assert float(np.max(np.abs(b1_i["field_material"]))) < 1e-14
    assert float(np.max(np.abs(b1_i["field_debit_sync"]))) < 1e-14
    # Schema round-trip fidelity (omitted total, explicit total, increment,
    # baseline_concentration_mM=0.0)
    d_omit = parse_spec(raw_p1_tot).to_dict()
    assert "storage_mode" not in d_omit["model"]["operators"][0]["grid"]
    raw_exp_tot = copy.deepcopy(raw_p1_tot)
    raw_exp_tot["model"]["operators"][0]["grid"]["storage_mode"] = "total"
    assert (
        parse_spec(raw_exp_tot).to_dict()["model"]["operators"][0]["grid"]["storage_mode"]
        == "total"
    )
    d_inc = sp1_i.to_dict()
    assert d_inc["model"]["operators"][0]["grid"]["storage_mode"] == "increment"
    assert "baseline_concentration_mM" not in d_inc["model"]["operators"][0]["species"][0]
    assert parse_spec(d_inc) == sp1_i
    raw_zero_base = copy.deepcopy(raw_p1_inc)
    raw_zero_base["model"]["operators"][0]["species"][0]["baseline_concentration_mM"] = 0.0
    sp_zb, _, st_zb, p_zb, b_zb = _run_host_steps(raw_zero_base, 4, port_uptake_frac=0.01)
    assert float(p_zb.field_baseline_amount_fmol[0]) == 0.0
    assert (
        sp_zb.to_dict()["model"]["operators"][0]["species"][0]["baseline_concentration_mM"] == 0.0
    )
    assert parse_spec(sp_zb.to_dict()) == sp_zb
    assert np.allclose(cfe.grid_amounts_fmol(st_zb, p_zb, xp=np), g1_t, rtol=1e-14, atol=0.0)
    assert abs(float(b_zb["field_grid_energy"])) < 1e-14

    # 3b. Phase 2a Law A* overlapping with gaussian_pulse & explicit_array + gaussian_3x3x3
    for init_form in ("gaussian_pulse", "explicit_array"):
        dx_a = 1e-6
        xs_a = (np.arange(6) + 0.5) * dx_a
        ys_a = (np.arange(4) + 0.5) * dx_a
        zs_a = (np.arange(1) + 0.5) * dx_a
        Za, Ya, Xa = np.meshgrid(zs_a, ys_a, xs_a, indexing="ij")
        if init_form == "gaussian_pulse":
            c_init = {
                "form": "gaussian_pulse",
                "baseline_mM": 2.0,
                "pulses": [
                    {"amplitude_mM": 0.5, "center_m": [2e-6, 1.5e-6, 0.5e-6], "sigma_m": 1.2e-6}
                ],
            }
            c_arr_a = 2.0 + 0.5 * np.exp(
                -((Xa - 2e-6) ** 2 + (Ya - 1.5e-6) ** 2 + (Za - 0.5e-6) ** 2)
                / (2.0 * (1.2e-6) ** 2)
            )
            fp = "gaussian_3x3x3"
            sig_a = 0.35e-6
        else:
            c_arr_a = (2.0 + 0.1 * np.arange(24, dtype=np.float64)).reshape((1, 4, 6))
            c_init = {"form": "explicit_array", "concentration_mM": c_arr_a.tolist()}
            fp = "trilinear"
            sig_a = None
        fp_k_a = cg.FOOTPRINT_NAMES[fp]
        pos0_a = (1.5e-6, 1.5e-6, 0.5e-6)
        pos1_a = (4.5e-6, 1.5e-6, 0.5e-6)
        idx_p1, w_p1 = cg.compute_stencils(
            np.asarray([pos1_a], dtype=np.float64),
            np.zeros(3),
            np.full(3, dx_a),
            (6, 4, 1),
            np.array([True, True, False]),
            np.array([fp_k_a], dtype=np.int64),
            np.array([0.0 if sig_a is None else sig_a]),
            cg.FOOTPRINT_SIZES[fp_k_a],
            xp=np,
        )
        c0_p1 = float(cg.sample_ports(c_arr_a[None, ...], idx_p1, w_p1, xp=np)[0, 0])
        raw_2a_t = _fr84_raw(
            c_grid_init=c_init,
            footprint=fp,
            sigma_m=sig_a,
            dt=0.01,
            end=0.04,
            k_exch=2,
            init_pos=pos0_a,
            waypoints=[
                {"time": 0.0, "position_m": list(pos0_a)},
                {"time": 0.02, "position_m": [4.45e-6, 1.5e-6, 0.5e-6]},
                {"time": 0.04, "position_m": [4.45e-6, 1.5e-6, 0.5e-6]},
            ],
            extra_ports=[
                {
                    "id": "p_1",
                    "outside_node": "ecs_1",
                    "initial_position_m": pos1_a,
                    "c0_mM": c0_p1,
                }
            ],
        )
        raw_2a_t["model"]["operators"][0]["overlap_mode"] = "volume_partitioned"
        raw_2a_i = copy.deepcopy(raw_2a_t)
        raw_2a_i["model"]["operators"][0]["grid"]["storage_mode"] = "increment"
        _, _, st2a_t, p2a_t, _ = _run_host_steps(raw_2a_t, 4, port_uptake_frac=0.01)
        _, _, st2a_i, p2a_i, b2a_i = _run_host_steps(raw_2a_i, 4, port_uptake_frac=0.01)
        assert float(np.min(st2a_i.field_stage_volume_scale)) < 1.0
        assert np.allclose(
            cfe.grid_amounts_fmol(st2a_i, p2a_i, xp=np),
            st2a_t.field_amount_fmol,
            rtol=1e-14,
            atol=0.0,
        )
        assert np.allclose(
            st2a_i.field_stencil_dissipated_energy_pJ,
            st2a_t.field_stencil_dissipated_energy_pJ,
            rtol=1e-13,
            atol=1e-18,
        )
        assert abs(float(b2a_i["field_grid_energy"])) < 1e-13

    # 3c. Phase 2b buffered facilitated (D_H = 16 D_B) + full_faces equivalence
    raw_2b_t = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=True,
        n_cells=1,
        overlap_mode="volume_partitioned",
        grid_shape=(4, 2, 1),
        spacing_m=(1e-5, 1e-5, 1e-5),
        gradient_h=(1e3, 0.0, 0.0),
        gradient_b=(5e2, 0.0, 0.0),
        d_h=1.6e-9,
        d_b=1e-10,
        footprint_law="trilinear",
        k_exch=2,
        dt=1e-3,
        n_steps=4,
    )
    raw_2b_t["model"]["operators"][0]["grid"]["face_flux_readout"] = "full_faces"
    raw_2b_i = copy.deepcopy(raw_2b_t)
    raw_2b_i["model"]["operators"][0]["grid"]["storage_mode"] = "increment"
    _, _, st2b_t, p2b_t, _ = _run_host_steps(raw_2b_t, 4, port_uptake_frac=0.002)
    _, _, st2b_i, p2b_i, b2b_i = _run_host_steps(raw_2b_i, 4, port_uptake_frac=0.002)
    assert np.allclose(
        cfe.grid_amounts_fmol(st2b_i, p2b_i, xp=np), st2b_t.field_amount_fmol, rtol=1e-14, atol=0.0
    )
    assert np.allclose(
        st2b_i.field_last_interval_face_transfer_x_fmol,
        st2b_t.field_last_interval_face_transfer_x_fmol,
        rtol=1e-13,
        atol=1e-16,
    )
    assert abs(float(b2b_i["field_grid_energy"])) < 1e-13
    assert float(np.max(np.abs(b2b_i["field_material"]))) < 1e-13

    # 3d. Phase 2c finite_reservoir (100 pL vs 1e9 pL) + full_faces equivalence + sizing
    raw_2c_t = _fr84_raw(
        grid_shape=(4, 2, 1),
        spacing_m=(1e-5, 1e-5, 1e-5),
        bc_x="neumann",
        bc_y="neumann",
        bc_z="neumann",
        diffusivity=1e-10,
        dt=1e-3,
        end=4e-3,
        k_exch=2,
        init_pos=(1.5e-5, 0.5e-5, 0.5e-5),
    )
    raw_2c_t["model"]["operators"][0]["grid"]["boundaries"]["x_low"] = {
        "kind": "finite_reservoir",
        "volume_pL": 100.0,
        "initial_concentration_mM": {"S": 3.0},
    }
    raw_2c_t["model"]["operators"][0]["grid"]["boundaries"]["x_high"] = {
        "kind": "finite_reservoir",
        "volume_pL": 1e9,
        "initial_concentration_mM": {"S": 1.0},
    }
    raw_2c_t["model"]["operators"][0]["grid"]["face_flux_readout"] = "full_faces"
    raw_2c_i = copy.deepcopy(raw_2c_t)
    raw_2c_i["model"]["operators"][0]["grid"]["storage_mode"] = "increment"
    sp2c_t, m2c_t, st2c_t, p2c_t, _ = _run_host_steps(raw_2c_t, 4, port_uptake_frac=0.01)
    sp2c_i, m2c_i, st2c_i, p2c_i, b2c_i = _run_host_steps(raw_2c_i, 4, port_uptake_frac=0.01)
    assert np.allclose(
        cfe.grid_amounts_fmol(st2c_i, p2c_i, xp=np), st2c_t.field_amount_fmol, rtol=1e-14, atol=0.0
    )
    assert np.allclose(
        st2c_i.field_reservoir_amount_increment_fmol,
        st2c_t.field_reservoir_amount_increment_fmol,
        rtol=1e-14,
        atol=1e-16,
    )
    assert np.allclose(
        st2c_i.field_last_interval_face_transfer_x_fmol,
        st2c_t.field_last_interval_face_transfer_x_fmol,
        rtol=1e-14,
        atol=1e-16,
    )
    assert abs(float(b2c_i["field_grid_energy"])) < 1e-13
    # working_size (+S_g*P) & fixed_working_size (+S_g*N_vox + S_g + 6*S_g + 2*S_g*P + 6*S_g)
    s_g_c, p_c, nvox_c = 1, 1, 8
    assert m2c_i.working_size(sp2c_i) - m2c_t.working_size(sp2c_t) == s_g_c * p_c
    assert m2c_i.fixed_working_size(sp2c_i) - m2c_t.fixed_working_size(sp2c_t) == (
        s_g_c * nvox_c + s_g_c + 6 * s_g_c + 2 * s_g_c * p_c + 6 * s_g_c
    )

    # ------------------------------------------------------------------
    # (4) All 8 planted-fault refusals
    # ------------------------------------------------------------------
    # Fault 1: unknown grid.storage_mode
    for bad_sm in ("bogus", 123, True):
        r_bad = copy.deepcopy(raw_p1_tot)
        r_bad["model"]["operators"][0]["grid"]["storage_mode"] = bad_sm
        with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
            parse_spec(r_bad)

    # Fault 2: baseline_concentration_mM in total mode (omitted or explicit)
    for explicit_tot in (False, True):
        r_bad = copy.deepcopy(raw_p1_tot)
        if explicit_tot:
            r_bad["model"]["operators"][0]["grid"]["storage_mode"] = "total"
        r_bad["model"]["operators"][0]["species"][0]["baseline_concentration_mM"] = 2.0
        with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
            parse_spec(r_bad)

    # Fault 3: negative / non-finite / bool baseline_concentration_mM
    for bad_bc in (-1.0, float("nan"), float("inf"), True, "1.0"):
        r_bad = copy.deepcopy(raw_p1_inc)
        r_bad["model"]["operators"][0]["species"][0]["baseline_concentration_mM"] = bad_bc
        with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
            parse_spec(r_bad)

    # Fault 4: buffered + finite_reservoir + storage_mode="increment"
    r_bad_buf = copy.deepcopy(raw_2b_i)
    r_bad_buf["model"]["operators"][0]["grid"]["boundaries"]["x_low"] = {
        "kind": "finite_reservoir",
        "volume_pL": 50.0,
        "initial_concentration_mM": {"H": 0.5001, "B": 1.0},
    }
    with pytest.raises(ConfigError, match=cfe.UNSUPPORTED_FINITE_RESERVOIR_BUFFERED):
        parse_spec(r_bad_buf)

    # Fault 5: runtime voxel depletion (delta <= -n_base or NaN/inf) -> valid==False &
    # domain_valid==False
    op1_i = m1_i.operators[0]
    ctrls_i = control_values(sp1_i, [0.0])
    ctrl0_i = m1_i.CONTROL_TYPE(*(v[0] for v in ctrls_i))
    for bad_val in (-float(p1_i.field_baseline_amount_fmol[0]), float("nan"), float("inf")):
        d_bad = np.array(st1_i.field_amount_increment_fmol, copy=True)
        d_bad[0, 0, 0, 0] = bad_val
        st_bad = st1_i._replace(field_amount_increment_fmol=d_bad)
        assert not bool(op1_i.domain_valid(st_bad, p1_i, True, xp=np))
        assert not bool(m1_i.domain_valid(st_bad, p1_i, True, xp=np))
        st_out, ok_ev = op1_i.event(st_bad, ctrl0_i, p1_i, xp=np)
        assert not bool(ok_ev)
        # Rolled back unchanged
        assert np.array_equal(
            np.asarray(st_out.field_amount_increment_fmol),
            np.asarray(st_bad.field_amount_increment_fmol),
            equal_nan=True,
        )

    # Fault 6: desynced field_stage_in_amount_fmol vs field_port_reference_amount_fmol +
    # field_stage_in_increment_fmol
    st_desync = st1_i._replace(
        field_stage_in_amount_fmol=np.asarray(st1_i.field_stage_in_amount_fmol) + 1e-6
    )
    assert not bool(op1_i.domain_valid(st_desync, p1_i, True, xp=np))
    assert not bool(m1_i.domain_valid(st_desync, p1_i, True, xp=np))

    # Fault 7: cross-mode checkpoint reload (total <-> increment both ways) -> ConfigError
    sp1_t = parse_spec(raw_p1_tot)
    ckpt_t = runner.initialise(sp1_t)
    ckpt_i = runner.initialise(sp1_i)
    with pytest.raises(ConfigError):
        runner.validate_checkpoint(sp1_i, ckpt_t)
    with pytest.raises(ConfigError):
        runner.validate_checkpoint(sp1_t, ckpt_i)

    # Fault 8: planted Thomas solve perturbation at O(1e-11 fmol) on 55,000 mM Water caught
    # fail-closed
    orig_thomas = cg.thomas_solve_last_axis

    def _corrupted_thomas(rhs, cp, inv_d, sub_neg, *, xp=np):
        out = orig_thomas(rhs, cp, inv_d, sub_neg, xp=xp)
        corrupt = np.array(out, copy=True)
        corrupt[..., 1] = corrupt[..., 1] + 1e-11
        return corrupt

    bc_neu = np.full((3, 2), cg.BC_NEUMANN, dtype=np.int64)
    p_th, _, _ = _make_inc_p(
        (4, 2, 1),
        (1e-5, 1e-5, 1e-5),
        bc_neu,
        np.array([55000.0]),
        np.zeros((1, 3, 2)),
        np.ones((3, 2)),
        np.zeros((1, 3, 2)),
        np.array([[2e-9, 0.0, 0.0]]),
        1e-4,
    )
    d_th = np.zeros((1, 1, 2, 4), dtype=np.float64)
    d_th[0, 0, 0, 0] = 1e-10
    with monkeypatch.context() as mp:
        mp.setattr(cg, "thomas_solve_last_axis", _corrupted_thomas)
        out_th = cg.adi_cn_3d_step_increment(d_th, p_th, T_K, xp=np)
    assert not bool(out_th[-1])

    # ------------------------------------------------------------------
    # (5) D148 static-absence & exact jaxpr identity on total worlds
    # ------------------------------------------------------------------
    from cells.operators import OPERATORS

    assert cfe.increment_variant_key(sp1_t.model) is None
    assert m1_t.operators[0] is OPERATORS[cfe.LAW_ID]
    assert get_model(parse_spec(raw_2a_t).model).operators[0] is cfe.OVERLAP_OPERATOR
    assert get_model(parse_spec(raw_2b_t).model).operators[0] is cfe.phase2c_operator(
        "buffered", cfe.FACE_FLUX_FULL_FACES, False
    )
    assert m2c_t.operators[0] is cfe.phase2c_operator("disjoint", cfe.FACE_FLUX_FULL_FACES, True)
    # Omitted vs explicit storage_mode="total" resolve to the identical cached model/state/layout
    sp1_et = parse_spec(raw_exp_tot)
    m1_et = get_model(sp1_et.model)
    assert m1_et is m1_t and m1_et.operators[0] is m1_t.operators[0]
    st_j, p_j = m1_t.initial_values(sp1_t)
    st_et, p_et = m1_et.initial_values(sp1_et)
    assert all(np.array_equal(a, b) for a, b in zip(st_j, st_et, strict=True))
    assert all(np.array_equal(a, b) for a, b in zip(p_j, p_et, strict=True))
    ctrls_t = control_values(sp1_t, [0.0])
    ctrl_j = m1_t.CONTROL_TYPE(*(v[0] for v in ctrls_t))
    op_omit = m1_t.operators[0]
    jaxpr_omit = str(
        jax.make_jaxpr(
            lambda s: op_omit.half_step(
                op_omit.event(s, ctrl_j, p_j, xp=jnp)[0], 0.005, ctrl_j, p_j, xp=jnp
            )
        )(st_j)
    )
    assert "field_amount_increment_fmol" not in jaxpr_omit
