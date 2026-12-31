"""Tier-2 compiled CPU JAX regressions for continuum_field_exchange@1:
extreme depletion / nonfinite guards, Law A* overlap & 32-port permutation invariance,
Phase 2a sigma switching & multi-gauge closure, and review regressions.

Split out of tests/unit/test_species_exchange.py (Tests 15, 16, 17, 21).
"""

from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pytest

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import ConfigError, parse_spec
from cells.registry.models import get_model
from tests.unit.test_species_exchange import R_SI, _fr84_phase2b_raw, _fr84_raw


def test_continuum_field_extreme_depletion_and_nonfinite_guards(monkeypatch):
    """FR-84 FP64 extreme-depletion (1 -> 2^-53 vs 1 -> 2^-54 fmol) and nonfinite guards:
    - nearest (w=1): accepts 2^-53, refuses 2^-54 fail-closed preserving voxel 1.0 with finite
      df_stage/mag_stage and zero RuntimeWarning (both unstage_ports [np & jit jnp] and half_step);
    - multi-voxel (w=[0.5, 0.5]): accepts 2^-54 with finite df_stage/mag_stage, zero
    NaN/RuntimeWarning,
      and < 1e-14 pJ energy closure (both unstage_ports [np & jit jnp] and half_step);
    - apply_event restaging and _grid_energy_residual/_grid_energy_magnitude at 1 -> 2^-54 stay
      finite with zero NaN/RuntimeWarning;
    - planted non-positive / NaN endpoints and monkeypatched nonfinite df_stage fail closed
    cleanly."""
    import warnings

    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe

    t_K = 310.0
    v_vox = 1.0
    tiny_53 = 2.0**-53
    tiny_54 = 2.0**-54

    unstage_jnp = jax.jit(
        lambda g, i, w, ni, no: cg.unstage_ports(g, i, w, ni, no, v_vox, t_K, xp=jnp)
    )
    df_jnp = jax.jit(
        lambda s0, s1, vol: (
            cg.ideal_dF_endpoints_pJ(s0, s1, vol, t_K, xp=jnp),
            cg.ideal_dF_endpoints_magnitude_pJ(s0, s1, vol, t_K, xp=jnp),
        )
    )

    def _exact_df_dec(n0, n1, vol):
        n0_d = Decimal.from_float(float(n0))
        n1_d = Decimal.from_float(float(n1))
        v_d = Decimal.from_float(float(vol))
        rt_d = Decimal("1e-3") * R_SI * Decimal("310")
        return float(rt_d * (n1_d * ((n1_d / v_d).ln() - 1) - n0_d * ((n0_d / v_d).ln() - 1)))

    # 1. Kernel unstage_ports & endpoint checks in both NumPy and jitted JAX (zero RuntimeWarning)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for xp, unstage_fn, df_fn in (
            (
                np,
                lambda g, i, w, ni, no: cg.unstage_ports(g, i, w, ni, no, v_vox, t_K, xp=np),
                lambda s0, s1, vol: (
                    cg.ideal_dF_endpoints_pJ(s0, s1, vol, t_K, xp=np),
                    cg.ideal_dF_endpoints_magnitude_pJ(s0, s1, vol, t_K, xp=np),
                ),
            ),
            (jnp, unstage_jnp, df_jnp),
        ):
            g_one = xp.asarray([[[[1.0]]]], dtype=xp.float64)
            idx_one = xp.asarray([[0]], dtype=xp.int64)
            w_one = xp.asarray([[1.0]], dtype=xp.float64)
            n_in = xp.asarray([[1.0]], dtype=xp.float64)

            # Nearest 1.0 -> 2^-53: accepted
            g53, q53, df53, mag53, ok53 = unstage_fn(
                g_one, idx_one, w_one, n_in, xp.asarray([[tiny_53]], dtype=xp.float64)
            )
            assert bool(ok53) and float(np.asarray(g53).ravel()[0]) == tiny_53
            assert float(np.asarray(q53)[0]) == 0.0
            assert np.isfinite(float(np.asarray(df53)[0])) and np.isfinite(
                float(np.asarray(mag53)[0])
            )
            df_g53 = float(
                np.sum(
                    cg.ideal_dF_endpoints_pJ(np.asarray(g_one), np.asarray(g53), v_vox, t_K, xp=np)
                )
            )
            assert abs(df_g53 - float(np.asarray(df53)[0]) + float(np.asarray(q53)[0])) < 1e-14

            # Nearest 1.0 -> 2^-54: refused fail-closed, original voxel 1.0 preserved, finite
            # df_stage/mag_stage
            g54, q54, df54, mag54, ok54 = unstage_fn(
                g_one, idx_one, w_one, n_in, xp.asarray([[tiny_54]], dtype=xp.float64)
            )
            assert not bool(ok54) and float(np.asarray(g54).ravel()[0]) == 1.0
            assert np.isfinite(float(np.asarray(q54)[0]))
            assert np.isfinite(float(np.asarray(df54)[0])) and np.isfinite(
                float(np.asarray(mag54)[0])
            )

            # Multi-voxel w = [0.5, 0.5] at 1.0 -> 2^-54: accepted, finite, exact energy closure
            g_two = xp.asarray([[[[1.0, 1.0]]]], dtype=xp.float64)
            idx_two = xp.asarray([[0, 1]], dtype=xp.int64)
            w_two = xp.asarray([[0.5, 0.5]], dtype=xp.float64)
            gm, qm, dfm, magm, okm = unstage_fn(
                g_two, idx_two, w_two, n_in, xp.asarray([[tiny_54]], dtype=xp.float64)
            )
            assert bool(okm) and np.array_equal(np.asarray(gm).ravel(), np.array([0.5, 0.5]))
            assert np.isfinite(float(np.asarray(qm)[0])) and float(np.asarray(qm)[0]) > 0.0
            assert np.isfinite(float(np.asarray(dfm)[0])) and np.isfinite(
                float(np.asarray(magm)[0])
            )
            df_gm = float(
                np.sum(
                    cg.ideal_dF_endpoints_pJ(np.asarray(g_two), np.asarray(gm), v_vox, t_K, xp=np)
                )
            )
            assert abs(df_gm - float(np.asarray(dfm)[0]) + float(np.asarray(qm)[0])) < 1e-14

            # Extreme ratio overflow/underflow & s0/volume overflow/underflow vs 50-digit Decimal
            extreme_pairs = [
                (1e-200, 1e200, 1.0),
                (1e-300, 1e10, 1.0),
                (1e200, 1e-200, 1.0),
                (1e300, 2e300, 1e-20),
                (1e-307, 2e-307, 1e15),
            ]
            if xp is np:
                # Subnormal endpoints (< DBL_MIN) checked in NumPy (XLA CPU flushes subnormals to 0)
                extreme_pairs.extend([(1e-315, 1.0, 1.0), (1e-315, 2e-315, 1e15)])
            for s0_v, s1_v, vol_v in extreme_pairs:
                val_e, mag_e = df_fn(
                    xp.asarray(s0_v, dtype=xp.float64),
                    xp.asarray(s1_v, dtype=xp.float64),
                    xp.asarray(vol_v, dtype=xp.float64),
                )
                want_e = _exact_df_dec(s0_v, s1_v, vol_v)
                got_e = float(np.asarray(val_e))
                assert np.isfinite(got_e) and np.isfinite(float(np.asarray(mag_e)))
                assert abs(got_e - want_e) <= 1e-13 * max(abs(want_e), 1e-300), (s0_v, s1_v, vol_v)

            # Ultra-extreme 2-voxel uptake 1e200 -> 1e-200 (gamma underflows to 0 -> phi(0+) == 1.0)
            g_big = xp.asarray([[[[1e200, 1e200]]]], dtype=xp.float64)
            gb1, qb, dfb, magb, okb = unstage_fn(
                g_big,
                idx_two,
                w_two,
                xp.asarray([[1e200]], dtype=xp.float64),
                xp.asarray([[1e-200]], dtype=xp.float64),
            )
            assert (
                bool(okb)
                and np.isfinite(float(np.asarray(qb)[0]))
                and float(np.asarray(qb)[0]) > 0.0
            )
            assert np.isfinite(float(np.asarray(dfb)[0])) and np.isfinite(
                float(np.asarray(magb)[0])
            )
            df_gb = float(
                np.sum(
                    cg.ideal_dF_endpoints_pJ(np.asarray(g_big), np.asarray(gb1), v_vox, t_K, xp=np)
                )
            )
            assert abs(df_gb - float(np.asarray(dfb)[0]) + float(np.asarray(qb)[0])) < 1e-13 * abs(
                float(np.asarray(dfb)[0])
            )

            # Planted non-positive / NaN endpoint & volume guards + grid = +inf (uptake & secretion)
            for bad_end in (0.0, -1.0, np.nan):
                val, mag_val = df_fn(
                    xp.asarray(1.0, dtype=xp.float64),
                    xp.asarray(bad_end, dtype=xp.float64),
                    xp.asarray(v_vox, dtype=xp.float64),
                )
                assert np.isnan(float(np.asarray(val))) and np.isnan(float(np.asarray(mag_val)))
            for bad_vol in (0.0, -1.0, np.nan, np.inf):
                val_v, mag_v = df_fn(
                    xp.asarray(1.0, dtype=xp.float64),
                    xp.asarray(0.5, dtype=xp.float64),
                    xp.asarray(bad_vol, dtype=xp.float64),
                )
                assert np.isnan(float(np.asarray(val_v))) and np.isnan(float(np.asarray(mag_v)))
            val0, _ = df_fn(
                xp.asarray(0.0, dtype=xp.float64),
                xp.asarray(1.0, dtype=xp.float64),
                xp.asarray(v_vox, dtype=xp.float64),
            )
            assert np.isnan(float(np.asarray(val0)))
            for bad_out in (0.0, np.nan):
                g_bad, _, _, _, ok_bad = unstage_fn(
                    g_two, idx_two, w_two, n_in, xp.asarray([[bad_out]], dtype=xp.float64)
                )
                assert not bool(ok_bad) and np.array_equal(np.asarray(g_bad), np.asarray(g_two))
            g_inf = xp.asarray([[[[np.inf, 1.0]]]], dtype=xp.float64)
            for n_out_v in (0.5, 1.5):
                g_inf_out, _, _, _, ok_inf = unstage_fn(
                    g_inf, idx_two, w_two, n_in, xp.asarray([[n_out_v]], dtype=xp.float64)
                )
                assert not bool(ok_inf) and np.array_equal(np.asarray(g_inf_out), np.asarray(g_inf))

    # 2. Public ContinuumFieldExchange half_step, apply_event & grid energy ledger at 2^-53 vs 2^-54
    # Use spacing (1e-4, 1e-5, 1e-6) so V_vox == 1.0 pL exactly in IEEE-754 float64.
    raw_near = _fr84_raw(
        grid_shape=(2, 1, 1),
        spacing_m=(1e-4, 1e-5, 1e-6),
        bc_x="neumann",
        bc_y="neumann",
        bc_z="neumann",
        diffusivity=0.0,
        footprint="nearest",
        k_exch=1,
        dt=0.01,
        end=0.02,
        init_pos=(0.5e-4, 0.5e-5, 0.5e-6),
        c_grid_init={"form": "explicit_array", "concentration_mM": [tiny_54, 1.0]},
    )
    spec_near = parse_spec(raw_near)
    model_near = get_model(spec_near.model)
    op_near = model_near.operators[0]
    st_near0, p_near0 = model_near.initial_values(spec_near)
    assert float(p_near0.field_voxel_volume_pL) == 1.0
    s_row = int(p_near0.field_species_rows[0])
    p_slot = int(p_near0.field_port_outside_slots[0])
    ctrls_near = control_values(spec_near, [0.0])
    ctrl_near0 = type(ctrls_near)(*(v[0] for v in ctrls_near))
    ctrl_at_vox1 = ctrl_near0._replace(
        field_port_anchor_position_m=np.array([[1.5e-4, 0.5e-5, 0.5e-6]], dtype=np.float64)
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        st_ev, ok_ev = op_near.event(st_near0, ctrl_at_vox1, p_near0, xp=np)
        assert bool(ok_ev)
        st_h1, ok_h1 = op_near.half_step(st_ev, 0.005, ctrl_at_vox1, p_near0, xp=np)
        assert bool(ok_h1)

        # Deplete staging node to 2^-53 (ref=2^-54, inc=2^-54 -> n_now=2^-53): accepted
        inc_53 = st_h1.extracellular_amount_increment.copy()
        inc_53[s_row, p_slot] = tiny_54
        st_post53, ok_post53 = op_near.half_step(
            st_h1._replace(extracellular_amount_increment=inc_53),
            0.005,
            ctrl_at_vox1,
            p_near0,
            xp=np,
        )
        assert bool(ok_post53) and float(st_post53.field_amount_fmol[0, 0, 0, 1]) == tiny_53
        assert (
            abs(float(op_near.own_ledgers(st_post53, p_near0, xp=np)["field_grid_energy"])) < 1e-14
        )

        # Deplete staging node to 2^-54 (ref=2^-54, inc=0.0 -> n_now=2^-54): refused, voxel 1.0
        # preserved
        inc_54 = st_h1.extracellular_amount_increment.copy()
        inc_54[s_row, p_slot] = 0.0
        st_post54, ok_post54 = op_near.half_step(
            st_h1._replace(extracellular_amount_increment=inc_54),
            0.005,
            ctrl_at_vox1,
            p_near0,
            xp=np,
        )
        assert not bool(ok_post54) and float(st_post54.field_amount_fmol[0, 0, 0, 1]) == 1.0

        # apply_event restaging 1.0 -> 2^-54 back onto voxel 0 (ref=2^-54, inc=1.0 -> n_after=2^-54)
        st_restage, ok_restage = op_near.event(st_ev, ctrl_near0, p_near0, xp=np)
        assert bool(ok_restage)
        want_restage = float(
            cg.ideal_dF_endpoints_pJ(np.array(1.0), np.array(tiny_54), v_vox, t_K, xp=np)
        )
        delta_rf = float(
            st_restage.field_restage_free_energy_pJ[0] - st_ev.field_restage_free_energy_pJ[0]
        )
        assert np.isfinite(delta_rf) and abs(delta_rf - want_restage) < 1e-14
        assert np.isfinite(float(st_restage.field_energy_magnitude_pJ[0]))

        # _grid_energy_residual & _grid_energy_magnitude at 1.0 -> 2^-54 (finite, exact) and 0.0
        # (NaN)
        grid_dep = st_near0.field_amount_fmol.copy()
        grid_dep[0, 0, 0, 1] = tiny_54
        row_dep = st_near0._replace(
            field_amount_fmol=grid_dep,
            field_stage_inner_energy_pJ=np.array([want_restage], dtype=np.float64),
        )
        res_dep = float(cfe._grid_energy_residual(row_dep, p_near0, xp=np))
        mag_dep = float(cfe._grid_energy_magnitude(row_dep, p_near0, xp=np))
        assert np.isfinite(res_dep) and abs(res_dep) < 1e-14 and np.isfinite(mag_dep)
        grid_zero = grid_dep.copy()
        grid_zero[0, 0, 0, 1] = 0.0
        assert np.isnan(
            float(
                cfe._grid_energy_residual(
                    row_dep._replace(field_amount_fmol=grid_zero), p_near0, xp=np
                )
            )
        )

    # 3. Public half_step multi-voxel (w=[0.5, 0.5]) at 1.0 -> 2^-54 + anchor-grid restage refusal
    raw_multi = _fr84_raw(
        grid_shape=(3, 1, 1),
        spacing_m=(1e-4, 1e-5, 1e-6),
        bc_x="neumann",
        bc_y="neumann",
        bc_z="neumann",
        diffusivity=0.0,
        footprint="trilinear",
        k_exch=1,
        dt=0.01,
        end=0.02,
        init_pos=(0.5e-4, 0.5e-5, 0.5e-6),
        c_grid_init={"form": "explicit_array", "concentration_mM": [tiny_54, 1.0, 1.0]},
    )
    spec_multi = parse_spec(raw_multi)
    model_multi = get_model(spec_multi.model)
    op_multi = model_multi.operators[0]
    st_m0, p_m0 = model_multi.initial_values(spec_multi)
    ctrls_m = control_values(spec_multi, [0.0])
    ctrl_mid = type(ctrls_m)(*(v[0] for v in ctrls_m))._replace(
        field_port_anchor_position_m=np.array([[2.0e-4, 0.5e-5, 0.5e-6]], dtype=np.float64)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        st_ev, ok_ev = op_multi.event(st_m0, ctrl_mid, p_m0, xp=np)
        assert bool(ok_ev) and float(st_ev.field_stage_in_amount_fmol[0, 0]) == 1.0
        st_h1, ok_h1 = op_multi.half_step(st_ev, 0.005, ctrl_mid, p_m0, xp=np)
        assert bool(ok_h1)
        inc_54 = st_h1.extracellular_amount_increment.copy()
        inc_54[s_row, p_slot] = 0.0
        st_post, ok_post = op_multi.half_step(
            st_h1._replace(extracellular_amount_increment=inc_54), 0.005, ctrl_mid, p_m0, xp=np
        )
        assert bool(ok_post)
        assert np.array_equal(st_post.field_amount_fmol[0, 0, 0, 1:], np.array([0.5, 0.5]))
        assert np.isfinite(float(st_post.field_stage_inner_energy_pJ[0]))
        assert np.isfinite(float(st_post.field_stencil_dissipated_energy_pJ[0]))
        assert np.isfinite(float(st_post.field_energy_magnitude_pJ[0]))
        assert abs(float(op_multi.own_ledgers(st_post, p_m0, xp=np)["field_grid_energy"])) < 1e-14

    # Unrepresentable restage on 1.0 anchor (ref=1.0, inc=0.0 -> n_in=2^-54 makes ref+inc==0.0):
    # refused
    raw_ref1 = _fr84_raw(
        grid_shape=(2, 1, 1),
        spacing_m=(1e-4, 1e-5, 1e-6),
        bc_x="neumann",
        bc_y="neumann",
        bc_z="neumann",
        diffusivity=0.0,
        footprint="nearest",
        k_exch=1,
        dt=0.01,
        end=0.02,
        init_pos=(0.5e-4, 0.5e-5, 0.5e-6),
        c_grid_init={"form": "explicit_array", "concentration_mM": [1.0, tiny_54]},
    )
    spec_ref1 = parse_spec(raw_ref1)
    model_ref1 = get_model(spec_ref1.model)
    op_ref1 = model_ref1.operators[0]
    st_r1, p_r1 = model_ref1.initial_values(spec_ref1)
    ctrl_r1 = control_values(spec_ref1, [0.0])
    ctrl_r1_v1 = type(ctrl_r1)(*(v[0] for v in ctrl_r1))._replace(
        field_port_anchor_position_m=np.array([[1.5e-4, 0.5e-5, 0.5e-6]], dtype=np.float64)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out_r1, ok_r1 = op_ref1.event(st_r1, ctrl_r1_v1, p_r1, xp=np)
        assert not bool(ok_r1)
        assert np.array_equal(
            out_r1.extracellular_amount_increment, st_r1.extracellular_amount_increment
        )

    # Large-ratio restaging in apply_event: 1e-300 -> 1e+10 mM (s1 / s0 > DBL_MAX) succeeds cleanly
    raw_jump = _fr84_raw(
        grid_shape=(2, 1, 1),
        spacing_m=(1e-4, 1e-5, 1e-6),
        bc_x="neumann",
        bc_y="neumann",
        bc_z="neumann",
        diffusivity=0.0,
        footprint="nearest",
        k_exch=1,
        dt=0.01,
        end=0.02,
        init_pos=(0.5e-4, 0.5e-5, 0.5e-6),
        c_grid_init={"form": "explicit_array", "concentration_mM": [1e-300, 1e10]},
    )
    spec_jump = parse_spec(raw_jump)
    model_jump = get_model(spec_jump.model)
    op_jump = model_jump.operators[0]
    st_j0, p_j0 = model_jump.initial_values(spec_jump)
    ctrl_j = control_values(spec_jump, [0.0])
    ctrl_j_v1 = type(ctrl_j)(*(v[0] for v in ctrl_j))._replace(
        field_port_anchor_position_m=np.array([[1.5e-4, 0.5e-5, 0.5e-6]], dtype=np.float64)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        st_j1, ok_j1 = op_jump.event(st_j0, ctrl_j_v1, p_j0, xp=np)
        assert bool(ok_j1)
        want_j = _exact_df_dec(1e-300, 1e10, v_vox)
        got_j = float(st_j1.field_restage_free_energy_pJ[0])
        assert np.isfinite(got_j) and abs(got_j - want_j) <= 1e-13 * abs(want_j)
        assert np.isfinite(float(st_j1.field_energy_magnitude_pJ[0]))

    # 4. Planted nonfinite df_stage guard (df_ok) in unstage_ports
    monkeypatch.setattr(cg, "ideal_dF_endpoints_pJ", lambda *a, **kw: np.full((1, 1), np.nan))
    g_two = np.array([[[[1.0, 1.0]]]], dtype=np.float64)
    g_out, _, df_out, _, ok_planted = cg.unstage_ports(
        g_two,
        np.array([[0, 1]], dtype=np.int64),
        np.array([[0.5, 0.5]], dtype=np.float64),
        np.array([[1.0]]),
        np.array([[0.5]]),
        v_vox,
        t_K,
        xp=np,
    )
    assert not bool(ok_planted) and np.isnan(float(df_out[0])) and np.array_equal(g_out, g_two)


def test_continuum_grid_law_a_star_overlap_32_ports_permutation_and_faults():
    """FR-84 Phase 2a Law A* kernel suite (NumPy + jax.jit jnp, zero RuntimeWarning, ~1 s):
    (1) unrescaled Law A counterexample at W_v=2 vs exact Law A* volume partitioning;
    (2) 2-cell 62.5% (W_v=1.25) and 100% (W_v=2.0) overlap with bitwise 0.0 permutation symmetry;
    (3) 32 heavily overlapping ports (max W_v > 6, 100x jump, 99.99% depletion + secretion + zero)
        closing energy, mass, slot debits, and reversed/shuffled permutation invariance;
    (4) disjoint reduction matching Phase 1 unstage_ports;
    (5) planted faults (corrupted sigma, non-positive stock, +inf grid, NaN, OOB index)."""
    import warnings

    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from cells.laws.electrochemistry import R
    from cells.numerics import continuum_grid as cg

    t_K = 310.0
    v_vox = 1.0
    rt = 1e-3 * R * t_K

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # 1. Exact unrescaled Law A counterexample at W_v = 2 (docs §2.1) vs Law A*
        n_v0 = 1.0
        assert n_v0 * (1.0 - 0.6 - 0.6) < 0.0  # Unrescaled 60% uptake drives voxel negative
        df_unrescaled = 2.0 * float(cg.ideal_dF_endpoints_pJ(1.0, 0.8, v_vox, t_K, xp=np))
        df_vox_20 = float(cg.ideal_dF_endpoints_pJ(1.0, 0.6, v_vox, t_K, xp=np))
        assert (
            df_unrescaled - df_vox_20 < -0.10
        )  # Unrescaled Law A violates Second Law (-0.1303 pJ)

        g_1v = np.array([[[[1.0]]]], dtype=np.float64)
        idx_2same = np.array([[0], [0]], dtype=np.int64)
        w_2same = np.array([[1.0], [1.0]], dtype=np.float64)
        sig2, wvox2 = cg.compute_overlap_partitions(idx_2same, w_2same, 1, xp=np)
        assert np.array_equal(wvox2, np.array([2.0]))
        assert np.array_equal(sig2, np.array([0.5, 0.5]))
        nin_2 = cg.sample_ports_partitioned(g_1v, idx_2same, w_2same, sig2, xp=np)
        assert np.array_equal(nin_2, np.array([[0.5, 0.5]]))
        # Symmetric 60% depletion on identical uniform voxel: N' = 0.4 > 0, Q_stencil ~ 0 (< 1e-30)
        g_out2, q2, df2, _, sd2, ok2 = cg.unstage_ports_overlapping(
            g_1v, idx_2same, w_2same, sig2, nin_2, nin_2 * 0.4, v_vox, t_K, xp=np
        )
        assert bool(ok2)
        assert abs(float(g_out2[0, 0, 0, 0]) - 0.4) < 1e-15
        assert np.all(q2 >= 0.0) and float(np.max(q2)) < 1e-30
        assert np.allclose(np.sum(sd2, axis=2), nin_2 * 0.6, atol=1e-15, rtol=0.0)
        df_g2 = float(np.sum(cg.ideal_dF_endpoints_pJ(g_1v, g_out2, v_vox, t_K, xp=np)))
        assert abs(float(np.sum(df2)) - df_g2 - float(np.sum(q2))) < 1e-14
        # Dyadic symmetric 50% depletion: exact bitwise 0.0 heat
        _, q2_dyad, _, _, _, ok2_dyad = cg.unstage_ports_overlapping(
            g_1v, idx_2same, w_2same, sig2, nin_2, nin_2 * 0.5, v_vox, t_K, xp=np
        )
        assert bool(ok2_dyad) and np.all(q2_dyad == 0.0)

        # 2. 2-cell 62.5% overlap (W_v = 1.25) & 100% overlap (W_v = 2.0) on steep gradient, np +
        # jit jnp
        g_grad = np.array([[[[0.01, 1.0, 0.05, 0.5]]]], dtype=np.float64)
        unstage_2_jnp = jax.jit(
            lambda g, i, wt, no: (
                lambda sig: (
                    sig,
                    *cg.unstage_ports_overlapping(
                        g,
                        i,
                        wt,
                        sig,
                        cg.sample_ports_partitioned(g, i, wt, sig, xp=jnp),
                        no,
                        v_vox,
                        t_K,
                        xp=jnp,
                    ),
                )
            )(cg.compute_overlap_partitions(i, wt, 4, xp=jnp)[0])
        )
        for idx_p, w_p, want_sig in (
            (
                np.array([[0, 1], [1, 2]], dtype=np.int64),
                np.array([[0.375, 0.625], [0.625, 0.375]], dtype=np.float64),
                np.array([0.8, 0.8]),
            ),
            (
                np.array([[0, 1], [0, 1]], dtype=np.int64),
                np.array([[0.25, 0.75], [0.25, 0.75]], dtype=np.float64),
                np.array([1.0 / 1.5, 1.0 / 1.5]),
            ),
        ):
            sig_np, _ = cg.compute_overlap_partitions(idx_p, w_p, 4, xp=np)
            assert np.allclose(sig_np, want_sig, atol=1e-15, rtol=0.0)
            nin_np = cg.sample_ports_partitioned(g_grad, idx_p, w_p, sig_np, xp=np)
            # Mixed: port 0 depletes 99.9%, port 1 secretes 2x
            nout_np = np.array([[nin_np[0, 0] * 1e-3, nin_np[0, 1] * 3.0]], dtype=np.float64)
            g_np, q_np, df_np, _, sd_np, ok_np = cg.unstage_ports_overlapping(
                g_grad, idx_p, w_p, sig_np, nin_np, nout_np, v_vox, t_K, xp=np
            )
            assert bool(ok_np) and np.all(g_np > 0.0) and np.all(q_np >= 0.0)
            df_g_np = float(np.sum(cg.ideal_dF_endpoints_pJ(g_grad, g_np, v_vox, t_K, xp=np)))
            assert abs(float(np.sum(df_np)) - df_g_np - float(np.sum(q_np))) < 1e-13
            assert np.allclose(np.sum(sd_np, axis=2), nin_np - nout_np, atol=1e-15, rtol=0.0)

            # Bitwise 0.0 permutation invariance for P = 2
            rev2 = np.array([1, 0])
            sig_r, _ = cg.compute_overlap_partitions(idx_p[rev2], w_p[rev2], 4, xp=np)
            g_r, q_r, df_r, _, sd_r, ok_r = cg.unstage_ports_overlapping(
                g_grad,
                idx_p[rev2],
                w_p[rev2],
                sig_r,
                nin_np[:, rev2],
                nout_np[:, rev2],
                v_vox,
                t_K,
                xp=np,
            )
            assert bool(ok_r)
            assert np.array_equal(g_r, g_np)
            assert np.array_equal(q_r[rev2], q_np)
            assert np.array_equal(sd_r[:, rev2, :], sd_np)

            # JAX JIT parity
            sig_j, g_j, q_j, df_j, _, sd_j, ok_j = unstage_2_jnp(
                jnp.asarray(g_grad), jnp.asarray(idx_p), jnp.asarray(w_p), jnp.asarray(nout_np)
            )
            assert bool(ok_j)
            assert np.max(np.abs(np.asarray(sig_j) - sig_np)) < 1e-15
            assert np.max(np.abs(np.asarray(g_j) - g_np)) < 1e-15
            assert np.max(np.abs(np.asarray(q_j) - q_np)) < 1e-15
            assert np.max(np.abs(np.asarray(sd_j) - sd_np)) < 1e-15

        # 3. 32 heavily overlapping ports (max W_v > 6, 100x jump, 99.99% depletion + secretion +
        # zero)
        rng = np.random.default_rng(20261209)
        shape32 = (4, 4, 2)
        nx, ny, nz = shape32
        n_vox32 = nx * ny * nz
        low32 = np.zeros(3, dtype=np.float64)
        dx32 = np.full(3, 1e-5, dtype=np.float64)
        per32 = np.array([True, True, False])
        # Cluster 32 ports around (1.5e-5, 1.5e-5, 0.8e-5) so max W_v > 6
        pos32 = np.column_stack(
            [
                rng.uniform(1.15e-5, 1.85e-5, size=32),
                rng.uniform(1.15e-5, 1.85e-5, size=32),
                rng.uniform(0.55e-5, 1.05e-5, size=32),
            ]
        )
        fp32 = np.full(32, cg.FOOTPRINT_TRILINEAR, dtype=np.int64)
        idx32, w32 = cg.compute_stencils(
            pos32, low32, dx32, shape32, per32, fp32, np.ones(32), 8, xp=np
        )
        sig32, wvox32 = cg.compute_overlap_partitions(idx32, w32, n_vox32, xp=np)
        assert float(np.max(wvox32)) > 6.0
        w_tilde_check = np.zeros(n_vox32, dtype=np.float64)
        np.add.at(w_tilde_check, idx32, sig32[:, None] * w32)
        assert float(np.max(w_tilde_check)) <= 1.0 + 16.0 * np.finfo(float).eps

        # 100x discontinuous jump, 2 species, scaled so total energy ~ O(1 pJ)
        grid32 = np.full((2, nz, ny, nx), 1e-3, dtype=np.float64)
        grid32[0, :, :, nx // 2 :] = 0.1
        grid32[1, :, : ny // 2, :] = 0.1
        grid32[1, :, ny // 2 :, :] = 1e-3
        nin32 = cg.sample_ports_partitioned(grid32, idx32, w32, sig32, xp=np)
        # Exact undistorted sampling: nin / (sigma * V_vox) == sample_ports / V_vox
        nraw32 = cg.sample_ports(grid32, idx32, w32, xp=np)
        assert np.allclose(nin32 / (sig32[None, :] * v_vox), nraw32 / v_vox, rtol=1e-14, atol=0.0)

        nout32 = nin32.copy()
        nout32[:, :12] = nin32[:, :12] * 1e-4  # 99.99% depletion
        nout32[:, 12:24] = nin32[:, 12:24] * 3.5  # strong secretion
        # ports 24:32 exact zero transfer
        g32_np, q32_np, df32_np, _, sd32_np, ok32_np = cg.unstage_ports_overlapping(
            grid32, idx32, w32, sig32, nin32, nout32, v_vox, t_K, xp=np
        )
        assert bool(ok32_np) and np.all(g32_np > 0.0) and np.all(q32_np >= 0.0)
        assert np.all(q32_np[24:] == 0.0) and np.all(sd32_np[:, 24:, :] == 0.0)
        ds32 = nin32 - nout32
        assert np.max(np.abs(np.sum(sd32_np, axis=2) - ds32)) < 1e-14
        assert np.max(np.abs((g32_np - grid32).sum(axis=(1, 2, 3)) + ds32.sum(axis=1))) < 1e-14
        df_g32 = float(np.sum(cg.ideal_dF_endpoints_pJ(grid32, g32_np, v_vox, t_K, xp=np)))
        assert abs(float(np.sum(df32_np)) - df_g32 - float(np.sum(q32_np))) < 1e-13

        # Reversed and random-shuffled 32-port 0-ULP bitwise permutation invariance (NumPy & JAX)
        part32_jnp = jax.jit(lambda i, wt: cg.compute_overlap_partitions(i, wt, n_vox32, xp=jnp))
        run32_jnp = jax.jit(
            lambda g, i, wt, s, ni, no: cg.unstage_ports_overlapping(
                g, i, wt, s, ni, no, v_vox, t_K, xp=jnp
            )
        )
        sig32_j, _ = part32_jnp(jnp.asarray(idx32), jnp.asarray(w32))
        g32_j, q32_j, df32_j, mag32_j, sd32_j, ok32_j = run32_jnp(
            jnp.asarray(grid32),
            jnp.asarray(idx32),
            jnp.asarray(w32),
            sig32_j,
            jnp.asarray(nin32),
            jnp.asarray(nout32),
        )
        assert bool(ok32_j)
        assert np.max(np.abs(np.asarray(g32_j) - g32_np)) < 1e-15
        assert np.max(np.abs(np.asarray(q32_j) - q32_np)) < 1e-15
        assert np.max(np.abs(np.asarray(sd32_j) - sd32_np)) < 1e-15

        for perm in (np.arange(31, -1, -1), rng.permutation(32)):
            inv_perm = np.argsort(perm)
            nin_p = np.ascontiguousarray(nin32[:, perm])
            nout_p = np.ascontiguousarray(nout32[:, perm])
            sig_p, _ = cg.compute_overlap_partitions(idx32[perm], w32[perm], n_vox32, xp=np)
            g_p, q_p, df_p, _, sd_p, ok_p = cg.unstage_ports_overlapping(
                grid32, idx32[perm], w32[perm], sig_p, nin_p, nout_p, v_vox, t_K, xp=np
            )
            assert bool(ok_p)
            assert np.array_equal(sig_p[inv_perm], sig32)
            assert np.array_equal(g_p, g32_np)
            assert np.array_equal(q_p[inv_perm], q32_np)
            assert np.array_equal(df_p[inv_perm], df32_np)
            assert np.array_equal(sd_p[:, inv_perm, :], sd32_np)

            sig_jp, _ = part32_jnp(jnp.asarray(idx32[perm]), jnp.asarray(w32[perm]))
            g_jp, q_jp, df_jp, mag_jp, sd_jp, ok_jp = run32_jnp(
                jnp.asarray(grid32),
                jnp.asarray(idx32[perm]),
                jnp.asarray(w32[perm]),
                sig_jp,
                jnp.asarray(nin_p),
                jnp.asarray(nout_p),
            )
            assert bool(ok_jp)
            assert np.array_equal(np.asarray(sig_jp)[inv_perm], np.asarray(sig32_j))
            assert np.array_equal(np.asarray(g_jp), np.asarray(g32_j))
            assert np.array_equal(np.asarray(q_jp)[inv_perm], np.asarray(q32_j))
            assert np.array_equal(np.asarray(df_jp)[inv_perm], np.asarray(df32_j))
            assert np.array_equal(np.asarray(mag_jp), np.asarray(mag32_j))
            assert np.array_equal(np.asarray(sd_jp)[:, inv_perm, :], np.asarray(sd32_j))

        # Exact zero-uptake bitwise 0.0 invariance
        g_zero, q_zero, df_zero, _, sd_zero, ok_zero = cg.unstage_ports_overlapping(
            grid32, idx32, w32, sig32, nin32, nin32, v_vox, t_K, xp=np
        )
        assert bool(ok_zero) and np.array_equal(g_zero, grid32)
        assert np.all(q_zero == 0.0) and np.all(df_zero == 0.0) and np.all(sd_zero == 0.0)

        # 3b. Order-invariance IEEE-754 boundary controls (NumPy & compiled CPU JAX):
        #     (a) 3-port allocation across all 6 permutations: exact W[0] == 1 + 2^-52 on all 6/6;
        # (b) 2-port return (2^-55, 2^-54) on shared 1.0 fmol voxel: both orders refuse & roll back.
        import itertools

        w_ctrl = np.array(
            [[1.0, 0.0], [2.0**-53, 1.0 - 2.0**-53], [2.0**-53, 1.0 - 2.0**-53]],
            dtype=np.float64,
        )
        idx_ctrl = np.array([[0, 1], [0, 1], [0, 1]], dtype=np.int64)
        part_ctrl_jnp = jax.jit(lambda i, wt: cg.compute_overlap_partitions(i, wt, 2, xp=jnp))
        for xp_b, pfn in (
            (np, lambda i, wt: cg.compute_overlap_partitions(i, wt, 2, xp=np)),
            (jnp, part_ctrl_jnp),
        ):
            sig_ref = None
            for perm3 in itertools.permutations(range(3)):
                p_arr = list(perm3)
                sig_c, wv_c = pfn(xp_b.asarray(idx_ctrl[p_arr]), xp_b.asarray(w_ctrl[p_arr]))
                wv_np = np.asarray(wv_c, dtype=np.float64)
                sig_np = np.asarray(sig_c, dtype=np.float64)
                assert wv_np[0] == 1.0 + 2.0**-52
                inv3 = np.argsort(p_arr)
                if sig_ref is None:
                    sig_ref = sig_np[inv3]
                else:
                    assert np.array_equal(sig_np[inv3], sig_ref)

        unstage_2p_jnp = jax.jit(
            lambda g, i, wt, s, ni, no: cg.unstage_ports_overlapping(
                g, i, wt, s, ni, no, v_vox, t_K, xp=jnp
            )
        )
        for xp_b, ufn in (
            (
                np,
                lambda g, i, wt, s, ni, no: cg.unstage_ports_overlapping(
                    g, i, wt, s, ni, no, v_vox, t_K, xp=np
                ),
            ),
            (jnp, unstage_2p_jnp),
        ):
            for order_ab in ((2.0**-55, 2.0**-54), (2.0**-54, 2.0**-55)):
                g_c, q_c, _, _, sd_c, ok_c = ufn(
                    xp_b.asarray([[[[1.0]]]], dtype=xp_b.float64),
                    xp_b.asarray([[0], [0]], dtype=xp_b.int64),
                    xp_b.asarray([[1.0], [1.0]], dtype=xp_b.float64),
                    xp_b.asarray([0.5, 0.5], dtype=xp_b.float64),
                    xp_b.asarray([[0.5, 0.5]], dtype=xp_b.float64),
                    xp_b.asarray([list(order_ab)], dtype=xp_b.float64),
                )
                assert not bool(ok_c)
                assert float(np.asarray(g_c).ravel()[0]) == 1.0
                assert np.all(np.asarray(sd_c) == 0.0)
                assert np.all(np.isfinite(np.asarray(q_c)))

        # 3c. Extreme secretion (1e-300 -> 1e+10), extreme uptake (1e200 -> 1e-200), and sub-ULP
        #     uptake (1 -> 2^-54) under RuntimeWarning=error in both NumPy and compiled CPU JAX
        from decimal import Decimal, localcontext

        with localcontext() as ctx:
            ctx.prec = 70
            rt_dec = Decimal("1e-3") * Decimal("8.31446261815324") * Decimal("310")

            def _df_dec(n0_d: Decimal, n1_d: Decimal, vol_d: Decimal) -> Decimal:
                return rt_dec * (
                    n1_d * ((n1_d / vol_d).ln() - 1) - n0_d * ((n0_d / vol_d).ln() - 1)
                )

            q_nu_dec = float(
                _df_dec(Decimal("1.5e-300"), Decimal("1e10"), Decimal(1))
                - _df_dec(
                    Decimal("1e-300"),
                    Decimal("1e-300") + Decimal("0.5") * (Decimal("1e10") - Decimal("1.5e-300")),
                    Decimal(1),
                )
                - _df_dec(
                    Decimal("2e-300"),
                    Decimal("2e-300") + Decimal("0.5") * (Decimal("1e10") - Decimal("1.5e-300")),
                    Decimal(1),
                )
            )

        extreme_cases = [
            # (grid, idx, w, sigma, n_in, n_out, expect_ok, expected_q_sum)
            ([[[[1e-300]]]], [[0]], [[1.0]], [1.0], [[1e-300]], [[1e10]], True, 0.0),
            (
                [[[[1e-300, 1e-300]]]],
                [[0, 1]],
                [[1.0, 0.0]],
                [1.0],
                [[1e-300]],
                [[1e10]],
                True,
                0.0,
            ),
            (
                [[[[1e-300]]]],
                [[0], [0]],
                [[1.0], [1.0]],
                [0.5, 0.5],
                [[0.5e-300, 0.5e-300]],
                [[1e10, 1e10]],
                True,
                0.0,
            ),
            (
                [[[[1e-300, 2e-300]]]],
                [[0, 1]],
                [[0.5, 0.5]],
                [1.0],
                [[1.5e-300]],
                [[1e10]],
                True,
                q_nu_dec,
            ),
            ([[[[1e200]]]], [[0]], [[1.0]], [1.0], [[1e200]], [[1e-200]], False, None),
            (
                [[[[1e200, 1e200]]]],
                [[0, 1], [0, 1]],
                [[0.5, 0.5], [0.5, 0.5]],
                [0.5, 0.5],
                [[0.5e200, 0.5e200]],
                [[1e-200, 1e-200]],
                True,
                None,
            ),
            ([[[[1.0]]]], [[0]], [[1.0]], [1.0], [[1.0]], [[2.0**-54]], False, None),
            (
                [[[[1.0]]]],
                [[0], [0]],
                [[1.0], [1.0]],
                [0.5, 0.5],
                [[0.5, 0.5]],
                [[2.0**-54, 2.0**-54]],
                True,
                None,
            ),
        ]
        for g_e, i_e, w_e, s_e, ni_e, no_e, exp_ok, exp_q in extreme_cases:
            for xp_b, ufn in (
                (
                    np,
                    lambda g, i, wt, s, ni, no: cg.unstage_ports_overlapping(
                        g, i, wt, s, ni, no, v_vox, t_K, xp=np
                    ),
                ),
                (jnp, unstage_2p_jnp),
            ):
                ge_out, qe_out, dfe_out, mage_out, sde_out, oke_out = ufn(
                    xp_b.asarray(g_e, dtype=xp_b.float64),
                    xp_b.asarray(i_e, dtype=xp_b.int64),
                    xp_b.asarray(w_e, dtype=xp_b.float64),
                    xp_b.asarray(s_e, dtype=xp_b.float64),
                    xp_b.asarray(ni_e, dtype=xp_b.float64),
                    xp_b.asarray(no_e, dtype=xp_b.float64),
                )
                assert bool(oke_out) is exp_ok
                assert np.all(np.isfinite(np.asarray(qe_out)))
                assert np.all(np.isfinite(np.asarray(dfe_out)))
                assert np.all(np.isfinite(np.asarray(mage_out)))
                if not exp_ok:
                    assert np.array_equal(np.asarray(ge_out), np.asarray(g_e, dtype=np.float64))
                    assert np.all(np.asarray(sde_out) == 0.0)
                else:
                    df_ge = float(
                        np.sum(
                            cg.ideal_dF_endpoints_pJ(
                                np.asarray(g_e, dtype=np.float64),
                                np.asarray(ge_out, dtype=np.float64),
                                v_vox,
                                t_K,
                                xp=np,
                            )
                        )
                    )
                    q_sum = float(np.sum(np.asarray(qe_out)))
                    df_sum = float(np.sum(np.asarray(dfe_out)))
                    assert abs(df_sum - df_ge - q_sum) <= 1e-13 * max(1.0, abs(df_sum), abs(df_ge))
                    if exp_q is not None:
                        assert abs(q_sum - exp_q) <= 1e-14 * max(1.0, abs(exp_q))

        # Tiny u_sec -> 0+ underflow (subnormal flush in XLA CPU at 4e-310 and FP64 underflow at
        # 4e-330): verify zero RuntimeWarning, exact First-Law closure, and NumPy/JAX parity
        idx_u0 = np.array([[0, 1], [0, 1]], dtype=np.int64)
        w_u0 = np.array([[0.25, 0.75], [0.75, 0.25]], dtype=np.float64)
        sig_u0, _ = cg.compute_overlap_partitions(idx_u0, w_u0, 2, xp=np)
        for hi_val, sec_mult in ((1e10, 10.0), (1e30, 10.0), (1e30, 1.0 + 1e-10)):
            g_u0 = np.array([[[[1e-300, hi_val]]]], dtype=np.float64)
            nin_u0 = cg.sample_ports_partitioned(g_u0, idx_u0, w_u0, sig_u0, xp=np)
            nout_u0 = np.array([[1e-300, float(nin_u0[0, 1]) * sec_mult]], dtype=np.float64)
            g_un, q_un, df_un, _, _, ok_un = cg.unstage_ports_overlapping(
                g_u0, idx_u0, w_u0, sig_u0, nin_u0, nout_u0, v_vox, t_K, xp=np
            )
            g_uj, q_uj, df_uj, _, _, ok_uj = unstage_2p_jnp(
                jnp.asarray(g_u0),
                jnp.asarray(idx_u0),
                jnp.asarray(w_u0),
                jnp.asarray(sig_u0),
                jnp.asarray(nin_u0),
                jnp.asarray(nout_u0),
            )
            assert bool(ok_un) and bool(ok_uj)
            q_uj_np = np.asarray(q_uj, dtype=np.float64)
            df_uj_np = np.asarray(df_uj, dtype=np.float64)
            g_uj_np = np.asarray(g_uj, dtype=np.float64)
            assert np.all(q_un > 0.0) and np.all(q_uj_np > 0.0)
            assert np.max(np.abs(q_un - q_uj_np)) <= 1e-13 * max(1.0, float(np.max(np.abs(q_un))))
            for tag_g, tag_q, tag_df in ((g_un, q_un, df_un), (g_uj_np, q_uj_np, df_uj_np)):
                df_g_u0 = float(np.sum(cg.ideal_dF_endpoints_pJ(g_u0, tag_g, v_vox, t_K, xp=np)))
                q_s_u0 = float(np.sum(tag_q))
                df_s_u0 = float(np.sum(tag_df))
                scale_u0 = max(1.0, abs(df_s_u0), abs(df_g_u0), abs(q_s_u0))
                assert abs(df_s_u0 - df_g_u0 - q_s_u0) <= 1e-13 * scale_u0

        # 4. Disjoint reduction (sigma == 1.0) matches Phase 1 unstage_ports
        idx_disj = np.array([[0, 1], [2, 3]], dtype=np.int64)
        w_disj = np.array([[0.3, 0.7], [0.6, 0.4]], dtype=np.float64)
        sig_d, _ = cg.compute_overlap_partitions(idx_disj, w_disj, 4, xp=np)
        assert np.array_equal(sig_d, np.ones(2))
        nin_d = cg.sample_ports(g_grad, idx_disj, w_disj, xp=np)
        nout_d = np.array([[nin_d[0, 0] * 0.25, nin_d[0, 1] * 2.2]], dtype=np.float64)
        gp1, qp1, dfp1, mp1, okp1 = cg.unstage_ports(
            g_grad, idx_disj, w_disj, nin_d, nout_d, v_vox, t_K, xp=np
        )
        gp2, qp2, dfp2, mp2, _, okp2 = cg.unstage_ports_overlapping(
            g_grad, idx_disj, w_disj, sig_d, nin_d, nout_d, v_vox, t_K, xp=np
        )
        assert bool(okp1) and bool(okp2)
        assert np.max(np.abs(gp2 - gp1)) <= 1e-15
        assert np.max(np.abs(qp2 - qp1)) <= 1e-15
        assert np.max(np.abs(dfp2 - dfp1)) <= 1e-15
        assert np.max(np.abs(mp2 - mp1)) <= 1e-15

        # 5. Planted faults in both NumPy and jitted JAX (zero RuntimeWarning, input grid preserved)
        for xp, fn in (
            (
                np,
                lambda g, i, wt, s, ni, no: cg.unstage_ports_overlapping(
                    g, i, wt, s, ni, no, v_vox, t_K, xp=np
                ),
            ),
            (jnp, run32_jnp),
        ):
            # 5a. Corrupted sigma = 1.0 when W_v > 1 (volume_partition_invariant)
            gb, _, _, _, _, okb = fn(
                xp.asarray(grid32),
                xp.asarray(idx32),
                xp.asarray(w32),
                xp.ones(32, dtype=xp.float64),
                xp.asarray(nin32),
                xp.asarray(nout32),
            )
            assert not bool(okb) and np.array_equal(np.asarray(gb), grid32)

            # 5b. Invalid sigma (0.0, 1.5, NaN)
            for bad_s in (0.0, 1.5, np.nan):
                s_bad = sig32.copy()
                s_bad[0] = bad_s
                gb, _, _, _, _, okb = fn(
                    xp.asarray(grid32),
                    xp.asarray(idx32),
                    xp.asarray(w32),
                    xp.asarray(s_bad),
                    xp.asarray(nin32),
                    xp.asarray(nout32),
                )
                assert not bool(okb) and np.array_equal(np.asarray(gb), grid32)

            # 5c. Non-positive / NaN / +inf staging inventory
            for bad_v in (0.0, -1.0, np.nan, np.inf):
                no_bad = nout32.copy()
                no_bad[0, 0] = bad_v
                gb, _, _, _, _, okb = fn(
                    xp.asarray(grid32),
                    xp.asarray(idx32),
                    xp.asarray(w32),
                    xp.asarray(sig32),
                    xp.asarray(nin32),
                    xp.asarray(no_bad),
                )
                assert not bool(okb) and np.array_equal(np.asarray(gb), grid32)

            # 5d. +inf and 0.0 grid voxels
            for bad_gv in (np.inf, 0.0, -0.5):
                g_bad = grid32.copy()
                g_bad[0, 0, 0, 0] = bad_gv
                gb, _, _, _, _, okb = fn(
                    xp.asarray(g_bad),
                    xp.asarray(idx32),
                    xp.asarray(w32),
                    xp.asarray(sig32),
                    xp.asarray(nin32),
                    xp.asarray(nout32),
                )
                assert not bool(okb) and np.array_equal(np.asarray(gb), g_bad, equal_nan=True)

            # 5e. Out-of-bounds voxel index
            idx_oob = idx32.copy()
            idx_oob[0, 0] = n_vox32
            gb, _, _, _, _, okb = fn(
                xp.asarray(grid32),
                xp.asarray(idx_oob),
                xp.asarray(w32),
                xp.asarray(sig32),
                xp.asarray(nin32),
                xp.asarray(nout32),
            )
            assert not bool(okb) and np.array_equal(np.asarray(gb), grid32)
            assert rt > 0.0


def test_continuum_field_exchange_phase2a_host_sigma_switching_multi_gauge_and_refusals():
    """FR-84 Phase 2a host-only operator, multi-gauge closure, dynamic sigma_p switching, and
    fail-closed refusal tests (~0.5 s):
    - Pure finite 2-cell world using closure.gauge_references=['port_0', 'port_1'] and
      overlap_mode='volume_partitioned' round-trips through to_dict/parse_spec;
    - Dynamic sigma_p transitions (1.0 -> 0.5 -> 1.0) close BOTH whole-system energy and
      field_grid_energy to < 1e-13 pJ at every mid-interval and boundary step;
    - Extended 6-check raw-voxel auditor and slot-debit conservation pass;
    - All Phase 2a refusals (invalid_overlap_mode, port_nongrid_mover_on_overlapping_port,
      reaction/buffer on overlapping port, multi_gauge_coupled_components) fail closed."""
    from cells.definitions.pump_composite_spec import to_dict
    from cells.operators import continuum_field_exchange as cfe
    from cells.registry.models import get_model

    def _two_cell_pure_finite(
        *,
        overlap_mode="volume_partitioned",
        pos0=(0.5e-6, 0.5e-6, 0.5e-6),
        pos1=(2.5e-6, 0.5e-6, 0.5e-6),
        k_exch=2,
        diffusivity=0.0,
        waypoints=None,
        extra_species=False,
    ):
        raw = _fr84_raw(
            grid_shape=(4, 1, 1),
            spacing_m=(1e-6, 1e-6, 1e-6),
            bc_x="neumann",
            bc_y="neumann",
            bc_z="neumann",
            diffusivity=diffusivity,
            footprint="nearest",
            k_exch=k_exch,
            dt=0.01,
            end=0.06,
            init_pos=pos0,
            c_grid_init={"form": "explicit_array", "concentration_mM": [2.0, 4.0, 1.0, 3.0]},
            extra_ports=[
                {
                    "id": "p1",
                    "outside_node": "port_1",
                    "footprint": {"law": "nearest"},
                    "exchange_interval_steps": k_exch,
                    "initial_position_m": list(pos1),
                }
            ],
        )
        # Re-bind cell_1 to port_1 and make pure finite 2-component closure with gauge_references
        v_vox = 1e-3
        c_init = [2.0, 4.0, 1.0, 3.0]
        i0 = int(pos0[0] // 1e-6)
        i1 = int(pos1[0] // 1e-6)
        raw["model"]["cells"].append(
            {
                "id": "cell_1",
                "volume_pL": 1.0,
                "initial_amount_fmol": {"Na": 10.0, "K": 140.0, "Cl": 150.0, "S": 0.2},
                "fixed_charge_equivalent_fmol": 0.0,
                "initial_charge_C": 0.0,
            }
        )
        raw["model"]["extracellular"][0]["initial_amount_fmol"]["S"] = c_init[i0] * v_vox
        raw["model"]["extracellular"][1]["initial_amount_fmol"]["S"] = c_init[i1] * v_vox
        raw["model"]["membranes"][1]["inside"] = "cell_1"
        raw["model"]["closure"] = {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_reference": None,
            "gauge_references": ["port_0", "port_1"],
        }
        raw["model"]["operators"][0]["overlap_mode"] = overlap_mode
        raw["execution"]["capacity"] = 2
        if waypoints is not None:
            raw["experiment"][cfe.TRAJECTORIES_KEY] = waypoints
        if extra_species:
            raw["model"]["species"].append({"id": "Q", "valence": 0, "standard_mu_RT": 0.0})
            for node in (*raw["model"]["cells"], *raw["model"]["extracellular"]):
                node["initial_amount_fmol"]["Q"] = 1.0 * node["volume_pL"]
            for mem in raw["model"]["membranes"]:
                mem["permeability_m_per_s"]["Q"] = 0.0
            raw["execution"]["material_balance_atol_fmol"]["Q"] = 1e-10
        return raw

    # 1. Round-trip + static variant selection + dynamic sigma_p switching (1.0 -> 0.5 -> 1.0)
    wps = {
        "p0": [
            {"time": 0.0, "position_m": [0.5e-6, 0.5e-6, 0.5e-6]},
            {"time": 0.02, "position_m": [1.5e-6, 0.5e-6, 0.5e-6]},
            {"time": 0.04, "position_m": [0.5e-6, 0.5e-6, 0.5e-6]},
        ],
        "p1": [
            {"time": 0.0, "position_m": [2.5e-6, 0.5e-6, 0.5e-6]},
            {"time": 0.02, "position_m": [1.5e-6, 0.5e-6, 0.5e-6]},
            {"time": 0.04, "position_m": [3.5e-6, 0.5e-6, 0.5e-6]},
        ],
    }
    raw = _two_cell_pure_finite(waypoints=wps, k_exch=2, diffusivity=0.0)
    spec = parse_spec(raw)
    rt_dict = to_dict(spec)
    assert rt_dict["model"]["closure"]["gauge_references"] == ["port_0", "port_1"]
    assert rt_dict["model"]["operators"][0]["overlap_mode"] == cfe.OVERLAP_PARTITIONED
    spec2 = parse_spec(rt_dict)
    assert to_dict(spec2) == rt_dict

    model = get_model(spec.model)
    assert model.operators[0] is cfe.OVERLAP_OPERATOR
    assert cfe.OVERLAP_OPERATOR.VIEW_FIELDS == ("extracellular_volume",)
    state, p = model.initial_values(spec)
    ctrl_all = control_values(spec, [0.0, 0.01, 0.02, 0.03, 0.04, 0.05])
    op = model.operators[0]
    assert np.array_equal(state.field_stage_volume_scale, np.ones(2))

    # Step through 3 intervals (6 steps): interval 0 disjoint (sigma=1), interval 1 stacked on vox 1
    # (sigma=0.5), interval 2 disjoint (sigma=1), checking EVERY mid-interval and boundary balance!
    s_row = int(p.field_species_rows[0])
    p_slots = p.field_port_outside_slots
    v_vox = float(p.field_voxel_volume_pL)
    cur = state
    sigmas_seen = []
    boundary_rows = [cur]
    for step_idx in range(6):
        c_row = type(ctrl_all)(*(v[step_idx] for v in ctrl_all))
        cur, ok_ev = op.event(cur, c_row, p, xp=np)
        assert bool(ok_ev)
        v_view = op.view(cur, p, None, xp=np)["extracellular_volume"]
        assert np.allclose(
            v_view[p_slots], cur.field_stage_volume_scale * v_vox, atol=0.0, rtol=1e-15
        )
        if step_idx % 2 == 0:
            sigmas_seen.append(cur.field_stage_volume_scale.copy())
        cur, ok_h1 = op.half_step(cur, 0.005, c_row, p, xp=np)
        assert bool(ok_h1)
        # Simulate coupled uptake on port 0 and secretion on port 1 at the live effective volume
        inc_ext = cur.extracellular_amount_increment.copy()
        inc_cell = cur.amount_increment.copy()
        dn0 = 0.05 * float(cur.field_stage_in_amount_fmol[0, 0])
        dn1 = -0.04 * float(cur.field_stage_in_amount_fmol[0, 1])
        inc_ext[s_row, p_slots[0]] -= dn0
        inc_cell[s_row, 0] += dn0
        inc_ext[s_row, p_slots[1]] -= dn1
        inc_cell[s_row, 1] += dn1
        cur = cur._replace(extracellular_amount_increment=inc_ext, amount_increment=inc_cell)
        cur, ok_h2 = op.half_step(cur, 0.005, c_row, p, xp=np)
        assert bool(ok_h2)
        assert bool(op.domain_valid(cur, p, None, xp=np))
        own = op.own_ledgers(cur, p, xp=np)
        assert float(np.max(np.abs(own["field_material"]))) < 1e-14
        assert float(np.max(np.abs(own["field_debit_sync"]))) < 1e-14
        assert abs(float(own["field_grid_energy"])) < 1e-13
        if step_idx % 2 == 1:
            boundary_rows.append(cur)
            # Check slot_debit sums to last_interval_uptake and equals -(grid_end - grid_start)
            ds_last = cur.field_last_interval_uptake_fmol
            sd_last = cur.field_last_interval_slot_debit_fmol
            assert np.max(np.abs(np.sum(sd_last, axis=2) - ds_last)) < 1e-15
            g_prev = boundary_rows[-2].field_amount_fmol[0].ravel()
            g_curr = cur.field_amount_fmol[0].ravel()
            scat = np.zeros_like(g_prev)
            np.add.at(scat, cur.field_anchored_voxels, sd_last[0])
            assert np.max(np.abs((g_curr - g_prev) + scat)) < 1e-15

    assert np.array_equal(sigmas_seen[0], np.array([1.0, 1.0]))
    assert np.array_equal(sigmas_seen[1], np.array([0.5, 0.5]))
    assert np.array_equal(sigmas_seen[2], np.array([1.0, 1.0]))
    assert float(np.max(np.abs(cur.field_volume_gauge_energy_pJ))) > 0.0

    # 2. Phase 2a refusals
    bad_mode = _two_cell_pure_finite(overlap_mode="bogus_mode")
    with pytest.raises(ConfigError, match=cfe.INVALID_OVERLAP_MODE):
        parse_spec(bad_mode)

    explicit_disj = _two_cell_pure_finite(overlap_mode=cfe.OVERLAP_DISJOINT)
    with pytest.raises(ConfigError, match=cfe.INVALID_OVERLAP_MODE):
        parse_spec(explicit_disj)

    nongrid_native = _two_cell_pure_finite(extra_species=True)
    nongrid_native["model"]["membranes"][0]["permeability_m_per_s"]["Q"] = 1e-8
    with pytest.raises(ConfigError, match=cfe.PORT_NONGRID_MOVER):
        parse_spec(nongrid_native)

    from cells.kinds import passive_routes

    nongrid_passive = _two_cell_pure_finite(extra_species=True)
    nongrid_passive["model"][passive_routes.MODEL_KEY] = [
        {
            "id": "q_route",
            "patch": "mem_0",
            "law": "cells.route.passive_neutral_permeation@1",
            "species": "Q",
            "permeability_m_per_s": 1e-8,
        }
    ]
    with pytest.raises(ConfigError, match=cfe.PORT_NONGRID_MOVER):
        parse_spec(nongrid_passive)

    # Multi-gauge closure refusals (multi_gauge_coupled_components)
    for mutate in (
        lambda r: r["model"]["closure"].update(gauge_references=["port_0"]),
        lambda r: r["model"]["closure"].update(gauge_references=["port_0", "port_0"]),
        lambda r: r["model"]["closure"].update(gauge_reference="port_0"),
        lambda r: r["model"]["extracellular"][0].update(reservoir=True),
        lambda r: r["model"]["extracellular"][1].update(boundary_potential_V=0.01),
        lambda r: (
            r["model"]["membranes"].append(
                {
                    "id": "mem_bridge",
                    "inside": "cell_0",
                    "outside": "port_1",
                    "area_m2": 1e-10,
                    "capacitance_F": 1e-12,
                    "permeability_m_per_s": {"Na": 0.0, "K": 0.0, "Cl": 0.0, "S": 0.0},
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                }
            ),
            r["experiment"]["membrane_controls"].append(
                {"membrane_id": "mem_bridge", "schedule": [{"time": 0.0, "availability": 1.0}]}
            ),
            r["execution"].update(membrane_capacity=3),
        ),
        lambda r: (
            r["model"]["junctions"].append(
                {
                    "id": "gj_01",
                    "sender": "cell_0",
                    "receiver": "cell_1",
                    "area_m2": 1e-12,
                    "permeability_m_per_s": {"Na": 1e-8, "K": 1e-8, "Cl": 1e-8, "S": 0.0},
                    "law": "cells.route.constant_field@1",
                    "gate": {
                        "law": "cells.junction.junction_voltage_relaxation@1",
                        "threshold_voltage_V": 0.03,
                        "minimum_open_fraction": 0.1,
                        "initial_gate": 1.0,
                    },
                }
            ),
            r["experiment"]["junction_controls"].append(
                {"junction_id": "gj_01", "schedule": [{"time": 0.0, "availability": 1.0}]}
            ),
            r["execution"].update(edge_capacity=1),
        ),
        lambda r: (
            r["model"]["faces"].append(
                {
                    "id": "face_01",
                    "sender": "port_0",
                    "receiver": "port_1",
                    "area_m2": 1e-12,
                    "length_m": 1e-6,
                    "diffusivity_m2_per_s": {"Na": 1e-9, "K": 1e-9, "Cl": 1e-9, "S": 0.0},
                    "law": "cells.route.logmean_electrodiffusion@1",
                }
            ),
            r["execution"].update(face_capacity=1),
        ),
    ):
        cand = _two_cell_pure_finite()
        mutate(cand)
        with pytest.raises(ConfigError, match="multi_gauge_coupled_components"):
            parse_spec(cand)

    # Reaction ON an overlapping continuum port is refused; cytosolic reaction beside overlapping
    # continuum port is admitted in BOTH declaration orders ([reactions, cfe] and [cfe, reactions])
    from cells.operators import species_reactions as sr
    from validation.tissue import species_reactions_fixtures as rfx

    def _with_rx(site_spec, cfe_first=False):
        cand = _two_cell_pure_finite(extra_species=True)
        cand["model"]["species"].append({"id": "P_prod", "valence": 0, "standard_mu_RT": -0.5})
        for node in (*cand["model"]["cells"], *cand["model"]["extracellular"]):
            node["initial_amount_fmol"]["P_prod"] = 0.5 * node["volume_pL"]
        for mem in cand["model"]["membranes"]:
            mem["permeability_m_per_s"]["P_prod"] = 0.0
        cand["execution"]["material_balance_atol_fmol"]["P_prod"] = 1e-10
        cfe_op = cand["model"]["operators"].pop()
        cfe_traj = cand["experiment"].pop(cfe.TRAJECTORIES_KEY)
        listed = [
            dict(id="Q", moieties={"Q": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
            dict(
                id="P_prod", moieties={"Q": 1}, standard_mu_RT=-0.5, catalogue=None, evidence=None
            ),
        ]
        rxs = [
            dict(
                id="q_iso",
                sites=site_spec,
                reactants={"Q": 1},
                products={"P_prod": 1},
                law=sr.PASSIVE_LAW,
                forward_rate_per_s=2.0,
                factors=[],
            )
        ]
        cand = rfx.with_reactions(cand, listed, rxs, [("q_iso", None, [(0.0, 1.0)])], c0=1000.0)
        if cfe_first:
            cand["model"]["operators"].insert(0, cfe_op)
        else:
            cand["model"]["operators"].append(cfe_op)
        cand["experiment"][cfe.TRAJECTORIES_KEY] = cfe_traj
        return cand

    with pytest.raises(ConfigError, match="changes the volumes it reads|" + cfe.UNSUPPORTED_COMP):
        parse_spec(_with_rx({"outside": ["port_0"]}, cfe_first=False))
    parse_spec(_with_rx({"cells": ["cell_0"]}, cfe_first=False))
    parse_spec(_with_rx({"cells": ["cell_0"]}, cfe_first=True))

    # Rapid proton buffer ON an overlapping continuum port is refused fail-closed in Phase 2a
    import math

    from cells.kinds import proton_buffer

    ln10 = math.log(10.0)
    cand_buf = _two_cell_pure_finite()
    cand_buf["model"]["species"].extend(
        [
            dict(id="H", valence=1, standard_mu_RT=0.0),
            dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-7.0 * ln10),
        ]
    )
    for node in (*cand_buf["model"]["cells"], *cand_buf["model"]["extracellular"]):
        node["initial_amount_fmol"]["H"] = 1e-4 * node["volume_pL"]
        node["initial_amount_fmol"]["B"] = 1e-4 * node["volume_pL"]
    for mem in cand_buf["model"]["membranes"]:
        mem["permeability_m_per_s"]["H"] = 0.0
        mem["permeability_m_per_s"]["B"] = 0.0
    cand_buf["execution"]["material_balance_atol_fmol"]["H"] = 1e-10
    cand_buf["execution"]["material_balance_atol_fmol"]["B"] = 1e-10
    cand_buf["model"][proton_buffer.MODEL_KEY] = [
        {
            "read_id": "cells.kind.rapid_proton_buffer@1",
            "proton_row": "H",
            "buffers": {"port_0": ["B"]},
            "k_on_per_mM_s": {"B": 1e7},
        }
    ]
    with pytest.raises(ConfigError, match=cfe.STAGE_READ_SPECIES):
        parse_spec(cand_buf)

    # 3. Public OverlappingContinuumFieldExchange.half_step order-invariance on (2^-55, 2^-54)
    #    return across BOTH declaration orders in NumPy and compiled CPU JAX
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    def _public_2p_control_spec(order_ab):
        raw_c = _fr84_raw(
            grid_shape=(2, 1, 1),
            spacing_m=(1e-4, 1e-5, 1e-6),  # V_vox == 1.0 pL exact
            bc_x="neumann",
            bc_y="neumann",
            bc_z="neumann",
            diffusivity=0.0,
            footprint="nearest",
            k_exch=1,
            dt=0.01,
            end=0.02,
            init_pos=(0.5e-4, 0.5e-5, 0.5e-6),
            c_grid_init={"form": "explicit_array", "concentration_mM": [2.0**-55, 1.0]},
            extra_ports=[
                {
                    "id": "p1",
                    "outside_node": "port_1",
                    "footprint": {"law": "nearest"},
                    "exchange_interval_steps": 1,
                    "initial_position_m": [0.5e-4, 0.5e-5, 0.5e-6],
                }
            ],
        )
        raw_c["model"]["cells"].append(
            {
                "id": "cell_1",
                "volume_pL": 1.0,
                "initial_amount_fmol": {"Na": 10.0, "K": 140.0, "Cl": 150.0, "S": 0.2},
                "fixed_charge_equivalent_fmol": 0.0,
                "initial_charge_C": 0.0,
            }
        )
        # Anchor initial staging reference at 2^-55 so endpoints 2^-55 and 2^-54 are exact
        # increments
        raw_c["model"]["extracellular"][0]["initial_amount_fmol"]["S"] = 2.0**-55
        raw_c["model"]["extracellular"][1]["initial_amount_fmol"]["S"] = 2.0**-55
        raw_c["model"]["membranes"][1]["inside"] = "cell_1"
        raw_c["model"]["closure"] = {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_reference": None,
            "gauge_references": ["port_0", "port_1"],
        }
        raw_c["model"]["operators"][0]["overlap_mode"] = cfe.OVERLAP_PARTITIONED
        raw_c["execution"]["capacity"] = 2
        spec_c = parse_spec(raw_c)
        mod_c = get_model(spec_c.model)
        op_c = mod_c.operators[0]
        st_c0, p_c0 = mod_c.initial_values(spec_c)
        ctrls_c = control_values(spec_c, [0.0])
        ctrl_v1 = type(ctrls_c)(*(v[0] for v in ctrls_c))._replace(
            field_port_anchor_position_m=np.array(
                [[1.5e-4, 0.5e-5, 0.5e-6], [1.5e-4, 0.5e-5, 0.5e-6]], dtype=np.float64
            )
        )
        st_ev, ok_ev = op_c.event(st_c0, ctrl_v1, p_c0, xp=np)
        assert bool(ok_ev) and np.array_equal(st_ev.field_stage_volume_scale, np.array([0.5, 0.5]))
        st_h1, ok_h1 = op_c.half_step(st_ev, 0.005, ctrl_v1, p_c0, xp=np)
        assert bool(ok_h1)
        inc = st_h1.extracellular_amount_increment.copy()
        sr_c = int(p_c0.field_species_rows[0])
        ps_c = p_c0.field_port_outside_slots
        ref_c = np.asarray(p_c0.extracellular_amount_reference)
        inc[sr_c, ps_c[0]] = order_ab[0] - float(ref_c[sr_c, ps_c[0]])
        inc[sr_c, ps_c[1]] = order_ab[1] - float(ref_c[sr_c, ps_c[1]])
        return op_c, st_h1._replace(extracellular_amount_increment=inc), ctrl_v1, p_c0

    jit_half = jax.jit(lambda s, c, pp: cfe.OVERLAP_OPERATOR.half_step(s, 0.005, c, pp, xp=jnp))
    for order_ab in ((2.0**-55, 2.0**-54), (2.0**-54, 2.0**-55)):
        op_c, st_in, ctrl_v1, p_c0 = _public_2p_control_spec(order_ab)
        assert op_c is cfe.OVERLAP_OPERATOR
        out_np, ok_np = op_c.half_step(st_in, 0.005, ctrl_v1, p_c0, xp=np)
        assert not bool(ok_np)
        assert float(out_np.field_amount_fmol[0, 0, 0, 1]) == 1.0
        st_j = type(st_in)(*(jnp.asarray(v) for v in st_in))
        ctrl_j = type(ctrl_v1)(*(jnp.asarray(v) for v in ctrl_v1))
        p_j = type(p_c0)(*(jnp.asarray(v) if isinstance(v, np.ndarray) else v for v in p_c0))
        out_j, ok_j = jit_half(st_j, ctrl_j, p_j)
        assert not bool(ok_j)
        assert float(np.asarray(out_j.field_amount_fmol)[0, 0, 0, 1]) == 1.0

    # 4. Multi-gauge cells.operator.cell_owned_compartments@1 refusal & representatives parity
    from cells.operators import compartments

    cand_comp = _two_cell_pure_finite()
    # Prepend a non-gauge finite outside node o_aux on component 0 before port_0
    cand_comp["model"]["extracellular"].insert(
        0,
        {
            "id": "o_aux",
            "volume_pL": 1e-3,
            "initial_amount_fmol": {"Na": 145e-3, "K": 5e-3, "Cl": 150e-3, "S": 2e-3},
            "fixed_charge_equivalent_fmol": 0.0,
            "initial_charge_C": 0.0,
            "reservoir": False,
            "boundary_potential_V": 0.0,
        },
    )
    cand_comp["model"]["membranes"].append(
        {
            "id": "mem_aux",
            "inside": "cell_0",
            "outside": "o_aux",
            "area_m2": 1e-10,
            "capacitance_F": 1e-12,
            "permeability_m_per_s": {"Na": 0.0, "K": 0.0, "Cl": 0.0, "S": 0.0},
            "law": "cells.route.constant_field@1",
            "pump": None,
            "calcium_pump": None,
        }
    )
    cand_comp["experiment"]["membrane_controls"].append(
        {"membrane_id": "mem_aux", "schedule": [{"time": 0.0, "availability": 1.0}]}
    )
    cand_comp["execution"]["extracellular_capacity"] = 3
    cand_comp["execution"]["membrane_capacity"] = 3
    spec_aux = parse_spec(cand_comp)
    # representatives() must select the declared gauge_references, NOT earlier non-gauge o_aux
    assert compartments.representatives(spec_aux.model) == frozenset({"port_0", "port_1"})
    # Declaring a closed compartment on a closure.gauge_references node must fail closed
    cand_comp["model"]["operators"].append(
        {
            "law": compartments.LAW_ID,
            "compartments": [
                {
                    "id": "c_bad",
                    "node": "port_0",
                    "patch": "mem_0",
                    "owner": "cell_0",
                    "label": "bad",
                    "reference": "test",
                }
            ],
        }
    )
    with pytest.raises(ConfigError, match="is the gauge"):
        parse_spec(cand_comp)


def test_continuum_review_regressions_gaussian_dilute_cap_zero_baseline_and_equal_d(tmp_path):
    """Compact independent regressions for external review Findings 2, 5, 6 (real cell_growth@1),
    9, and 10 (fast pure-NumPy host-step + direct kernel checks, plus tiny compiled-JAX
    exact-at-cap D505 barrier parity)."""
    import jax
    import jax.numpy as jnp

    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe
    from cells.records import continuum_replay as crep
    from cells.records import spatial_replay as srec
    from cells.records import spatial_replay_validate as V
    from tests.unit.test_spatial_replay_recorder import entries as replay_entries
    from tests.unit.test_spatial_replay_recorder import stored as replay_stored

    def _run_ops_host(spec):
        m = get_model(spec.model)
        st, p = m.initial_values(spec)
        dt_h = float(spec.execution.dt)
        n_st = round(float(spec.experiment.end_time) / dt_h)
        times = [round(k * dt_h, 10) for k in range(n_st + 1)]
        ctrls_all = control_values(spec, times)
        hist = [st]
        for k in range(n_st):
            ctrl = m.CONTROL_TYPE(*(np.asarray(v)[k] for v in ctrls_all))
            for op in m.events:
                st, ok = op.event(st, ctrl, p, xp=np)
                if not bool(ok):
                    return False, k, hist, p, m
            for op in m.splits:
                st, ok = m._half_step(op, st, 0.5 * dt_h, ctrl, p, xp=np)
                if not bool(ok):
                    return False, k, hist, p, m
            for op in reversed(m.splits):
                st, ok = m._half_step(op, st, 0.5 * dt_h, ctrl, p, xp=np)
                if not bool(ok):
                    return False, k, hist, p, m
            for op in m.operators:
                if not bool(op.domain_valid(st, p, True, xp=np)):
                    return False, k, hist, p, m
            hist.append(st)
        return True, n_st, hist, p, m

    # 1. Finding 2: narrow Gaussian stencil (3x3x1, (1, 1, 50) um, sigma=0.5 um, z: 25 -> 1 um)
    vals_2 = (
        np.array([[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]], dtype=float)
        .ravel()
        .tolist()
    )
    for mode in ("total", "increment"):
        raw2 = _fr84_raw(
            grid_shape=(3, 3, 1),
            spacing_m=(1e-6, 1e-6, 50e-6),
            c_grid_init={"form": "explicit_array", "concentration_mM": vals_2},
            footprint="gaussian_3x3x3",
            sigma_m=0.5e-6,
            init_pos=(1.5e-6, 1.5e-6, 25e-6),
            waypoints=[
                {"time": 0.0, "position_m": [1.5e-6, 1.5e-6, 25e-6]},
                {"time": 1e-3, "position_m": [1.5e-6, 1.5e-6, 1e-6]},
                {"time": 2e-3, "position_m": [1.5e-6, 1.5e-6, 1e-6]},
            ],
            diffusivity=0.0,
            permeability=0.0,
            dt=1e-3,
            end=2e-3,
            k_exch=1,
        )
        raw2["model"]["operators"][0]["grid"]["storage_mode"] = mode
        ok2, _, hist2, _, _ = _run_ops_host(parse_spec(raw2))
        assert ok2
        for st in hist2:
            assert np.isclose(
                float(st.field_sampled_concentration_mM[0, 0]), 2.0, rtol=1e-14, atol=0.0
            )
        w_fin = np.asarray(hist2[-1].field_anchored_weights[0])
        v_fin = np.asarray(hist2[-1].field_anchored_voxels[0])
        active_map = {int(v): float(w) for v, w in zip(v_fin, w_fin, strict=True) if w > 0.0}
        assert set(active_map) == set(range(9)) and max(active_map, key=active_map.get) == 4
        assert abs(sum(active_map.values()) - 1.0) <= 16.0 * np.finfo(float).eps
    # Invalid Gaussian rows fail closed with NaN weights (never silent voxel-0 fallback)
    _, w_bad = cg.compute_stencils(
        np.array([[1.5e-6, 1.5e-6, 1.0e-6]], dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.array([1e-6, 1e-6, 50e-6], dtype=np.float64),
        (3, 3, 1),
        np.zeros(3, dtype=bool),
        np.array([cg.FOOTPRINT_GAUSSIAN], dtype=np.int64),
        np.array([0.0], dtype=np.float64),
        27,
        xp=np,
    )
    assert np.all(np.isnan(w_bad))

    # 2. Finding 5: standalone max_dilute_volume_fraction=0.10 moving 2% -> 16% (with & without
    # cell_growth)
    for storage, om, with_g in (
        ("total", "disjoint_only", False),
        ("total", "disjoint_only", True),
        ("total", "volume_partitioned", False),
        ("increment", "disjoint_only", False),
        ("increment", "volume_partitioned", False),
    ):
        raw5 = _fr84_raw(
            grid_shape=(2, 2, 2),
            spacing_m=(1e-6, 1e-6, 1e-6),
            c_grid_init={"form": "uniform", "concentration_mM": 2.0},
            footprint="trilinear",
            init_pos=(1.0e-6, 1.0e-6, 1.0e-6),
            waypoints=[
                {"time": 0.0, "position_m": [1.0e-6, 1.0e-6, 1.0e-6]},
                {"time": 2e-3, "position_m": [0.5e-6, 0.5e-6, 0.5e-6]},
                {"time": 3e-3, "position_m": [0.5e-6, 0.5e-6, 0.5e-6]},
            ],
            diffusivity=0.0,
            permeability=0.0,
            dt=1e-3,
            end=3e-3,
            k_exch=1,
        )
        raw5["model"]["cells"][0]["volume_pL"] = 0.00016
        raw5["model"]["operators"][0]["overlap_mode"] = om
        raw5["model"]["operators"][0]["grid"]["storage_mode"] = storage
        raw5["model"]["operators"][0]["max_dilute_volume_fraction"] = 0.10
        if with_g:
            raw5["model"]["operators"].insert(
                0, {"law": "cells.operator.membrane_entity_state@1", "populations": []}
            )
            raw5["model"]["operators"].append(
                {
                    "law": "cells.operator.cell_growth@1",
                    "cells": [
                        {
                            "cell_id": "cell_0",
                            "patches": [
                                {"membrane_id": "mem_0", "specific_capacitance_F_per_m2": 0.01}
                            ],
                            "area_coupling": "explicit",
                        }
                    ],
                    "max_dilute_volume_fraction": 0.10,
                }
            )
            raw5["experiment"]["growth_controls"] = [
                {
                    "cell_id": "cell_0",
                    "schedule": [
                        {"time": 0.0, "volume_rate_pL_per_s": 0.0, "area_rate_m2_per_s": 0.0}
                    ],
                }
            ]
        ok5, stopped5, _, _, _ = _run_ops_host(parse_spec(raw5))
        assert (not ok5) and stopped5 == 2, (storage, om, with_g, ok5, stopped5)

    # Exact-at-cap (== 0.10, non-dyadic V_vox=0.003 pL, V_cell=0.0003 pL) acceptance in NumPy &
    # compiled JAX
    raw5_eq = _fr84_raw(
        grid_shape=(2, 2, 2),
        spacing_m=(1e-6, 1e-6, 3e-6),
        c_grid_init={"form": "uniform", "concentration_mM": 2.0},
        footprint="trilinear",
        init_pos=(1.0e-6, 1.0e-6, 3.0e-6),
        waypoints=[
            {"time": 0.0, "position_m": [1.0e-6, 1.0e-6, 3.0e-6]},
            {"time": 1e-3, "position_m": [0.5e-6, 0.5e-6, 1.5e-6]},
            {"time": 2e-3, "position_m": [0.5e-6, 0.5e-6, 1.5e-6]},
        ],
        diffusivity=0.0,
        permeability=0.0,
        dt=1e-3,
        end=2e-3,
        k_exch=1,
    )
    raw5_eq["model"]["cells"][0]["volume_pL"] = 0.0003
    raw5_eq["model"]["operators"][0]["max_dilute_volume_fraction"] = 0.10
    ok5_eq, _, hist5_eq, p5_eq, _ = _run_ops_host(parse_spec(raw5_eq))
    assert ok5_eq
    st_cap = hist5_eq[-1]
    from typing import NamedTuple

    class _CapState(NamedTuple):
        field_anchored_voxels: object
        field_anchored_weights: object

    class _CapLayout(NamedTuple):
        volume: object
        active: object
        field_port_cell_weights: object
        field_voxel_volume_pL: object
        field_max_dilute_volume_fraction: object

    s_cap = _CapState(st_cap.field_anchored_voxels, st_cap.field_anchored_weights)
    q_cap = _CapLayout(
        p5_eq.volume,
        p5_eq.active,
        p5_eq.field_port_cell_weights,
        p5_eq.field_voxel_volume_pL,
        p5_eq.field_max_dilute_volume_fraction,
    )
    assert bool(
        cfe._dilute_volume_fraction_ok(
            s_cap, s_cap.field_anchored_voxels, s_cap.field_anchored_weights, 8, q_cap, xp=np
        )
    )
    j_cap = jax.jit(
        lambda s, q: cfe._dilute_volume_fraction_ok(
            s, s.field_anchored_voxels, s.field_anchored_weights, 8, q, xp=jnp
        )
    )
    s_cap_j = jax.tree.map(jnp.asarray, s_cap)
    q_cap_j = jax.tree.map(jnp.asarray, q_cap)
    assert bool(j_cap(s_cap_j, q_cap_j))
    q_over = q_cap._replace(volume=np.asarray(q_cap.volume) * (1.0 + 1e-12))
    assert not bool(
        cfe._dilute_volume_fraction_ok(
            s_cap, s_cap.field_anchored_voxels, s_cap.field_anchored_weights, 8, q_over, xp=np
        )
    )
    assert not bool(j_cap(s_cap_j, jax.tree.map(jnp.asarray, q_over)))

    # Shared-voxel port-order invariance (Lean ce42d867e): [0.008, 0.035, 0.042] at 0.085 and
    # [0.0075, 0.0082, 0.0084] at nextafter(0.0241, 0.0) across all 6 permutations (init, NumPy,
    # JAX)
    import math
    from itertools import permutations

    s_ord = _CapState(
        np.ones((3, 1), dtype=np.int64),
        np.ones((3, 1), dtype=np.float64),
    )
    s_ord_j = jax.tree.map(jnp.asarray, s_ord)
    j_ord = jax.jit(
        lambda s, q: cfe._dilute_volume_fraction_ok(
            s, s.field_anchored_voxels, s.field_anchored_weights, 4, q, xp=jnp
        )
    )
    for vols_ord, lim_ord in (
        ((0.008, 0.035, 0.042), 0.085),
        ((0.0075, 0.0082, 0.0084), 0.0241),
    ):
        for cap_ord, exp_ord in (
            (math.nextafter(lim_ord, 0.0), False),
            (lim_ord, True),
            (math.nextafter(lim_ord, 1.0), True),
        ):
            for perm in permutations(range(3)):
                pcw = np.eye(3, dtype=np.float64)[list(perm)]
                q_ord = _CapLayout(
                    np.asarray(vols_ord, dtype=np.float64),
                    np.ones(3, dtype=bool),
                    pcw,
                    np.asarray(1.0, dtype=np.float64),
                    np.asarray(cap_ord, dtype=np.float64),
                )
                assert (
                    bool(
                        cfe._dilute_volume_fraction_ok(
                            s_ord,
                            s_ord.field_anchored_voxels,
                            s_ord.field_anchored_weights,
                            4,
                            q_ord,
                            xp=np,
                        )
                    )
                    is exp_ord
                )
                assert bool(j_ord(s_ord_j, jax.tree.map(jnp.asarray, q_ord))) is exp_ord
    # Host init exact-rational check on 3 shared-voxel nearest ports (V_vox = 1.0 pL):
    for vols_ord, cap_ord, perm, exp_ord in (
        ((0.008, 0.035, 0.042), 0.085, (1, 2, 0), True),
        ((0.0075, 0.0082, 0.0084), math.nextafter(0.0241, 0.0), (0, 1, 2), False),
    ):
        raw_ord = _fr84_raw(
            grid_shape=(4, 1, 1),
            spacing_m=(1e-4, 1e-5, 1e-6),
            c_grid_init={"form": "uniform", "concentration_mM": 1.0},
            footprint="nearest",
            init_pos=(1.5e-4, 5e-6, 5e-7),
            diffusivity=0.0,
            permeability=0.0,
            dt=1e-2,
            end=2e-2,
            k_exch=1,
            extra_ports=[
                {
                    "id": f"p{i}",
                    "outside_node": f"port_{i}",
                    "initial_position_m": [1.5e-4, 5e-6, 5e-7],
                }
                for i in (1, 2)
            ],
        )
        proto_c = raw_ord["model"]["cells"].pop()
        for i, v_i in enumerate(vols_ord):
            raw_ord["model"]["cells"].append(
                {
                    **proto_c,
                    "id": f"cell_{i}",
                    "volume_pL": v_i,
                    "initial_amount_fmol": {
                        k: n * v_i for k, n in proto_c["initial_amount_fmol"].items()
                    },
                }
            )
            raw_ord["model"]["membranes"][i]["inside"] = f"cell_{i}"
        raw_ord["model"]["closure"].update(
            gauge_reference=None, gauge_references=[f"port_{i}" for i in range(3)]
        )
        raw_ord["execution"]["capacity"] = 3
        op_ord = raw_ord["model"]["operators"][0]
        op_ord.update(overlap_mode=cfe.OVERLAP_PARTITIONED, max_dilute_volume_fraction=cap_ord)
        op_ord["ports"] = [op_ord["ports"][i] for i in perm]
        if exp_ord:
            sp_ord = parse_spec(raw_ord)
            get_model(sp_ord.model).initial_values(sp_ord)
        else:
            with pytest.raises(ConfigError, match="initial voxel cellular volume fraction"):
                parse_spec(raw_ord)

    # 3. Finding 6 end-to-end check: real cell_growth@1 states (0.002 -> 0.003 -> 0.004 pL) into
    # ContinuumReplayRecorder
    raw6 = _fr84_raw(
        grid_shape=(2, 2, 2),
        spacing_m=(5e-6, 5e-6, 5e-6),
        c_grid_init={"form": "uniform", "concentration_mM": 2.0},
        footprint="nearest",
        init_pos=(2.5e-6, 2.5e-6, 2.5e-6),
        diffusivity=0.0,
        permeability=0.0,
        dt=1e-3,
        end=2e-3,
        k_exch=1,
    )
    raw6["model"]["cells"][0]["volume_pL"] = 0.002
    raw6["model"]["cells"][0]["initial_amount_fmol"]["S"] = 0.004
    raw6["model"]["operators"].insert(
        0, {"law": "cells.operator.membrane_entity_state@1", "populations": []}
    )
    raw6["model"]["operators"].append(
        {
            "law": "cells.operator.cell_growth@1",
            "cells": [
                {
                    "cell_id": "cell_0",
                    "patches": [{"membrane_id": "mem_0", "specific_capacitance_F_per_m2": 0.01}],
                    "area_coupling": "explicit",
                }
            ],
            "max_dilute_volume_fraction": 0.10,
        }
    )
    raw6["experiment"]["growth_controls"] = [
        {
            "cell_id": "cell_0",
            "schedule": [{"time": 0.0, "volume_rate_pL_per_s": 1.0, "area_rate_m2_per_s": 0.0}],
        }
    ]
    spec6 = parse_spec(raw6)
    ok6, _, hist6, p6, _ = _run_ops_host(spec6)
    assert ok6 and np.allclose(
        [float(p6.volume[0] + s.growth_volume_increment_pL[0]) for s in hist6],
        [0.002, 0.003, 0.004],
        rtol=1e-14,
    )
    pkg6 = tmp_path / "growth-e2e-pkg"
    meta6 = crep.ContinuumPackageMetadata(
        experiment={
            "id": "growth-e2e",
            "title": "Growth e2e",
            "question": "Does ContinuumReplayRecorder track real cell_growth@1 volumes?",
            "description": "Real cell_growth@1 host states exported to Spatial Replay v2.",
            "status": "Synthetic unit test fixture: not judged",
            "judgement": {"judged": False},
        },
        subjects=[{"id": "cell_0", "label": "Growing cell", "taxon": 83333}],
        provenance={"says": "Written by tests/unit/test_species_exchange.py."},
        visibility="public",
        licence="MIT",
        created_utc="2026-12-15T00:00:00Z",
        source=srec.producer_source("Growth e2e test", "1.0", clean=True),
    )
    opts6 = crep.ContinuumReplayOptions(
        run_id="growth-e2e",
        run_label="Growth e2e",
        include_intracellular_species=("S",),
        primary_field_species="S",
    )
    with crep.ContinuumReplayRecorder(pkg6, spec6, metadata=meta6, options=opts6) as r6:
        r6.record_initial(0.0, hist6[0])
        for k in (1, 2):
            r6.record_live_segment(
                SimpleNamespace(
                    end_time=k * 1e-3,
                    end_step=k,
                    checkpoint=SimpleNamespace(state=hist6[k]),
                    propulsion=None,
                    observations=None,
                    field_readout=None,
                    port_positions=None,
                )
            )
        rep6 = r6.finalize()
    assert [rep6["readable"], rep6["problems"], rep6["notes"]] == [True, [], []]
    assert V.check(pkg6)["problems"] == []
    tracks6, _ = replay_entries(pkg6, "growth-e2e")
    got6 = replay_stored(pkg6, tracks6["cell-conc-S"][0]["arrays"]["value"], "growth-e2e").ravel()
    assert np.allclose(got6, [2.0, 4.0 / 3.0, 1.0], rtol=1e-12, atol=0.0)

    # 4. Finding 9: explicit zero baseline preserves [3e-17, 1.0] and [1e-18, 1.0] mM (neutral &
    # buffered)
    for trace in (3e-17, 1e-18):
        raw9 = _fr84_raw(
            grid_shape=(2, 1, 1),
            spacing_m=(1e-6, 1e-6, 1e-6),
            c_grid_init={"form": "explicit_array", "concentration_mM": [trace, 1.0]},
            footprint="nearest",
            init_pos=(0.5e-6, 0.5e-6, 0.5e-6),
            diffusivity=0.0,
            permeability=0.0,
            dt=1e-3,
            end=1e-3,
            k_exch=1,
        )
        raw9["model"]["operators"][0]["grid"]["storage_mode"] = "increment"
        raw9["model"]["operators"][0]["species"][0]["baseline_concentration_mM"] = 0.0
        sp9 = parse_spec(raw9)
        m9 = get_model(sp9.model)
        st9, p9 = m9.initial_values(sp9)
        c0_9 = float(
            (p9.field_baseline_amount_fmol[0] + st9.field_amount_increment_fmol[0, 0, 0, 0])
            / p9.field_voxel_volume_pL
        )
        assert np.isclose(c0_9, trace, rtol=1e-14, atol=0.0)

    # 5. Finding 10: equal-D buffered increment diffusion tiny ±5e-17 fmol gradient (r=0.1 -> 4/9 *
    # 5e-17)
    raw10 = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=False,
        n_cells=1,
        grid_shape=(2, 1, 1),
        spacing_m=(1e-5, 1e-5, 1e-5),
        d_h=4e-8,
        d_b=4e-8,
        leak_perm=0.0,
        k_exch=1,
        dt=1e-3,
        n_steps=1,
    )
    cfe10 = next(o for o in raw10["model"]["operators"] if o["law"] == cfe.LAW_ID)
    cfe10["grid"]["storage_mode"] = "increment"
    cfe10["grid"]["face_flux_readout"] = cfe.FACE_FLUX_FULL_FACES
    sp10 = parse_spec(raw10)
    m10 = get_model(sp10.model)
    st10, p10 = m10.initial_values(sp10)
    bp10 = cfe._closure_params_from_layout(p10)
    d10_init = np.zeros_like(st10.field_amount_increment_fmol)
    d10_init[:, 0, 0, 0] = +5e-17
    d10_init[:, 0, 0, 1] = -5e-17
    p10_init = p10._replace(field_initial_increment_fmol=d10_init.copy())
    d10_out, q10, src10, sink10, work10, mag10, flx10, ok10 = (
        cg.adi_cn_3d_step_buffered_readout_increment(
            d10_init,
            p10_init,
            p10_init.temperature,
            bp10,
            face_flux_readout=cfe.FACE_FLUX_FULL_FACES,
            xp=np,
        )
    )
    expected10 = (4.0 / 9.0) * 5e-17
    assert bool(ok10)
    assert np.allclose(d10_out[:, 0, 0, 0], expected10, rtol=1e-12, atol=0.0)
    assert np.allclose(d10_out[:, 0, 0, 1], -expected10, rtol=1e-12, atol=0.0)
    assert np.allclose(
        flx10[0][..., :-1] - flx10[0][..., 1:], d10_out - d10_init, rtol=1e-14, atol=0.0
    )
    row10 = st10._replace(
        field_amount_increment_fmol=d10_out,
        field_diff_dissipated_energy_pJ=q10,
        field_bc_source_fmol=src10,
        field_bc_sink_fmol=sink10,
        field_bc_work_pJ=work10,
        field_energy_magnitude_pJ=mag10,
    )
    led10 = m10.operators[0].own_ledgers(row10, p10_init, xp=np)
    assert float(np.max(np.abs(led10["field_material"]))) <= 1e-30
    assert abs(float(led10["field_grid_energy"])) <= 1e-20
