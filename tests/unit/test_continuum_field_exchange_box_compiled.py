"""Tier-2 compiled CPU JAX regressions for physical-contact box stencils, mixed-footprint
parity, non-dyadic dx boundary alignment & partial vmap, declaration round-trip, fail-closed
refusals, and external review Findings 2, 3, and 5.

Split out of tests/unit/test_species_exchange.py (Test 22 Sections 1-7, non-dyadic, & 9-11).
"""

import numpy as np
import pytest

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import ConfigError, parse_spec
from cells.registry.models import get_model
from tests.unit.test_species_exchange import _fr84_phase2b_raw, _make_box_world_raw


def test_physical_contact_box_stencils_and_refusals():
    """Change 3 Groups 1 & 2: exact 1D-premerged 3D box overlap stencils across 2 um, 1 um,
    anisotropic, periodic-wrapped, and mixed-footprint grids (NumPy == jax.jit), declaration
    round-trip, and fail-closed schema/volume/margin/stage-amount refusals."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe

    # 1. 2 um cube on 2 um mesh: M=(2,2,2), K=8, rho=1, exact interior equivalence to trilinear
    low = np.zeros(3, dtype=np.float64)
    dx2 = np.full(3, 2e-6, dtype=np.float64)
    per_f = np.zeros(3, dtype=bool)
    pts_2um = np.array(
        [
            [3.0e-6, 3.0e-6, 3.0e-6],  # voxel center -> 1 active voxel (weight 1.0)
            [4.0e-6, 4.0e-6, 4.0e-6],  # vertex -> 8 equal 1/8 weights
            [2.37e-6, 3.81e-6, 4.19e-6],  # arbitrary interior point
        ],
        dtype=np.float64,
    )
    idx_box2, w_box2 = cg.compute_stencils(
        pts_2um,
        low,
        dx2,
        (4, 4, 4),
        per_f,
        np.full(3, cg.FOOTPRINT_BOX, dtype=np.int64),
        np.ones(3),
        8,
        box_sizes_m=np.full((3, 3), 2e-6),
        box_span_xyz=(2, 2, 2),
        xp=np,
    )
    idx_tri2, w_tri2 = cg.compute_stencils(
        pts_2um,
        low,
        dx2,
        (4, 4, 4),
        per_f,
        np.full(3, cg.FOOTPRINT_TRILINEAR, dtype=np.int64),
        np.ones(3),
        8,
        xp=np,
    )
    assert idx_box2.shape == (3, 8)
    for p_i in range(3):
        act_b = w_box2[p_i] > 0.0
        act_t = w_tri2[p_i] > 0.0
        map_b = {
            int(i): float(w) for i, w in zip(idx_box2[p_i, act_b], w_box2[p_i, act_b], strict=True)
        }
        map_t = {
            int(i): float(w) for i, w in zip(idx_tri2[p_i, act_t], w_tri2[p_i, act_t], strict=True)
        }
        assert set(map_b) == set(map_t)
        for v_i in map_b:
            assert np.isclose(map_b[v_i], map_t[v_i], rtol=1e-14, atol=1e-15)
        assert len(map_b) == int(np.sum(act_b))
        assert abs(float(np.sum(w_box2[p_i])) - 1.0) <= 4.0 * np.finfo(float).eps

    # 2. 2 um cube on 1 um mesh: M=(3,3,3), K=27, rho=8
    dx1 = np.full(3, 1e-6, dtype=np.float64)
    pts_1um = np.array(
        [
            [2.0e-6, 2.0e-6, 2.0e-6],  # aligned to [1,3)^3 -> 8 voxels x 1/8 (f = 1.0)
            [
                2.5e-6,
                2.5e-6,
                2.5e-6,
            ],  # centered at voxel (2,2,2) -> 27 voxels: 1/8, 1/16, 1/32, 1/64
        ],
        dtype=np.float64,
    )
    idx_box1, w_box1 = cg.compute_stencils(
        pts_1um,
        low,
        dx1,
        (6, 6, 6),
        per_f,
        np.full(2, cg.FOOTPRINT_BOX, dtype=np.int64),
        np.ones(2),
        27,
        box_sizes_m=np.full((2, 3), 2e-6),
        box_span_xyz=(3, 3, 3),
        xp=np,
    )
    assert idx_box1.shape == (2, 27)
    act0 = w_box1[0] > 0.0
    assert int(np.sum(act0)) == 8
    assert np.allclose(w_box1[0, act0], 1.0 / 8.0, rtol=0.0, atol=1e-15)
    assert float(np.max(8.0 * w_box1[0])) <= 1.0 + 4.0 * np.finfo(float).eps
    act1 = w_box1[1] > 0.0
    assert int(np.sum(act1)) == 27
    assert np.isclose(float(np.max(w_box1[1])), 1.0 / 8.0, rtol=0.0, atol=1e-15)
    assert np.isclose(float(np.min(w_box1[1, act1])), 1.0 / 64.0, rtol=0.0, atol=1e-15)
    assert float(np.max(8.0 * w_box1[1])) <= 1.0 + 4.0 * np.finfo(float).eps
    for p_i in (0, 1):
        act = w_box1[p_i] > 0.0
        assert len(set(idx_box1[p_i, act].tolist())) == int(np.sum(act))
        assert abs(float(np.sum(w_box1[p_i])) - 1.0) <= 4.0 * np.finfo(float).eps

    # 3. Anisotropic box & mesh: spacing=(1, 2, 0.5) um, size=(2, 2, 1) um -> span=(3, 2, 3), K=18,
    # rho=4
    dx_aniso = np.array([1e-6, 2e-6, 0.5e-6], dtype=np.float64)
    sz_aniso = np.array([[2e-6, 2e-6, 1e-6]], dtype=np.float64)
    pos_aniso = np.array([[2.25e-6, 3.5e-6, 1.25e-6]], dtype=np.float64)
    idx_an, w_an = cg.compute_stencils(
        pos_aniso,
        low,
        dx_aniso,
        (6, 4, 6),
        per_f,
        np.array([cg.FOOTPRINT_BOX], dtype=np.int64),
        np.ones(1),
        18,
        box_sizes_m=sz_aniso,
        box_span_xyz=(3, 2, 3),
        xp=np,
    )
    act_an = w_an[0] > 0.0
    assert len(set(idx_an[0, act_an].tolist())) == int(np.sum(act_an))
    assert abs(float(np.sum(w_an[0])) - 1.0) <= 4.0 * np.finfo(float).eps
    assert float(np.max(4.0 * w_an[0])) <= 1.0 + 4.0 * np.finfo(float).eps
    # Analytical 1D overlaps: x=[1.25, 3.25] -> {1:0.75, 2:1.0, 3:0.25}/2; y=[2.5, 4.5] -> {1:0.75,
    # 2:0.25}; z=[0.75, 1.75] -> {1:0.25, 2:0.5, 3:0.25}/1
    expected_an = {}
    for ix, wx in ((1, 0.375), (2, 0.5), (3, 0.125)):
        for iy, wy in ((1, 0.75), (2, 0.25)):
            for iz, wz in ((1, 0.25), (2, 0.5), (3, 0.25)):
                expected_an[ix + 6 * (iy + 4 * iz)] = wx * wy * wz
    got_an = {int(i): float(w) for i, w in zip(idx_an[0, act_an], w_an[0, act_an], strict=True)}
    assert set(got_an) == set(expected_an)
    for k_v, exp_w in expected_an.items():
        assert np.isclose(got_an[k_v], exp_w, rtol=1e-14, atol=1e-15)

    # 4. Periodic wrap-around pre-merge when M_d > N_d (N=(2,2,2), dx=1 um, L=2 um -> M=(3,3,3)
    # wraps!)
    idx_wrap, w_wrap = cg.compute_stencils(
        np.array([[0.3e-6, 0.7e-6, 1.2e-6]], dtype=np.float64),
        low,
        dx1,
        (2, 2, 2),
        np.ones(3, dtype=bool),
        np.array([cg.FOOTPRINT_BOX], dtype=np.int64),
        np.ones(1),
        27,
        box_sizes_m=np.full((1, 3), 2e-6),
        box_span_xyz=(3, 3, 3),
        xp=np,
    )
    act_wrap = w_wrap[0] > 0.0
    assert int(np.sum(act_wrap)) == 8  # every voxel in 2x2x2 appears AT MOST ONCE!
    assert len(set(idx_wrap[0, act_wrap].tolist())) == 8
    assert np.allclose(w_wrap[0, act_wrap], 1.0 / 8.0, rtol=1e-14, atol=1e-15)
    assert abs(float(np.sum(w_wrap[0])) - 1.0) <= 4.0 * np.finfo(float).eps

    # 5. Mixed-footprint NumPy == jax.jit parity (box + nearest + trilinear + gaussian_3x3x3)
    mix_pos = np.array(
        [
            [2.3e-6, 2.7e-6, 2.5e-6],
            [1.4e-6, 3.2e-6, 2.1e-6],
            [3.6e-6, 2.2e-6, 3.8e-6],
            [2.5e-6, 3.5e-6, 2.5e-6],
        ],
        dtype=np.float64,
    )
    mix_kinds = np.array(
        [cg.FOOTPRINT_BOX, cg.FOOTPRINT_NEAREST, cg.FOOTPRINT_TRILINEAR, cg.FOOTPRINT_GAUSSIAN],
        dtype=np.int64,
    )
    mix_sigmas = np.array([1.0, 1.0, 1.0, 0.75e-6], dtype=np.float64)
    mix_boxes = np.array(
        [[2e-6, 2e-6, 2e-6], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64
    )
    idx_np, w_np = cg.compute_stencils(
        mix_pos,
        low,
        dx1,
        (6, 6, 6),
        per_f,
        mix_kinds,
        mix_sigmas,
        27,
        box_sizes_m=mix_boxes,
        box_span_xyz=(3, 3, 3),
        xp=np,
    )
    j_sten = jax.jit(
        lambda pos, kinds, sig, bsz: cg.compute_stencils(
            pos,
            jnp.asarray(low),
            jnp.asarray(dx1),
            (6, 6, 6),
            jnp.asarray(per_f),
            kinds,
            sig,
            27,
            box_sizes_m=bsz,
            box_span_xyz=(3, 3, 3),
            xp=jnp,
        )
    )
    idx_j, w_j = j_sten(
        jnp.asarray(mix_pos),
        jnp.asarray(mix_kinds),
        jnp.asarray(mix_sigmas),
        jnp.asarray(mix_boxes),
    )
    assert np.array_equal(idx_np, np.asarray(idx_j))
    assert np.allclose(w_np, np.asarray(w_j), rtol=1e-14, atol=1e-15)

    # 6. Declaration round-trip (isotropic scalar & anisotropic 3-list) + FootprintSpec equality
    for size_val, expect_list in ((2e-6, False), ([2e-6, 2e-6, 1e-6], True)):
        raw_rt = _make_box_world_raw(
            grid_shape=(6, 6, 6),
            spacing_m=(1e-6, 1e-6, 1e-6),
            box_size_m=size_val,
            init_pos=(3e-6, 3e-6, 3e-6),
        )
        sp_rt = parse_spec(raw_rt)
        decl_rt = sp_rt.model.operators[0]
        d_rt = cfe.declaration_to_dict(decl_rt)
        rt_size = d_rt["ports"][0]["footprint"]["size_m"]
        assert isinstance(rt_size, list) is expect_list
        assert (
            sp_rt.to_dict()["model"]["operators"][0]["ports"][0]["footprint"]["size_m"] == rt_size
        )
    sp_iso_s = parse_spec(
        _make_box_world_raw(
            grid_shape=(6, 6, 6),
            spacing_m=(1e-6, 1e-6, 1e-6),
            box_size_m=2e-6,
            init_pos=(3e-6, 3e-6, 3e-6),
        )
    )
    sp_iso_l = parse_spec(
        _make_box_world_raw(
            grid_shape=(6, 6, 6),
            spacing_m=(1e-6, 1e-6, 1e-6),
            box_size_m=[2e-6, 2e-6, 2e-6],
            init_pos=(3e-6, 3e-6, 3e-6),
        )
    )
    assert (
        sp_iso_s.model.operators[0].ports[0].footprint
        == sp_iso_l.model.operators[0].ports[0].footprint
    )
    assert isinstance(
        cfe.declaration_to_dict(sp_iso_s.model.operators[0])["ports"][0]["footprint"]["size_m"],
        float,
    )
    assert isinstance(
        cfe.declaration_to_dict(sp_iso_l.model.operators[0])["ports"][0]["footprint"]["size_m"],
        list,
    )

    # 7. Fail-closed refusals (Group 2)
    # 7a. size_m > grid extent -> INVALID_GRID
    raw_big = _make_box_world_raw(
        grid_shape=(4, 4, 4),
        spacing_m=(1e-6, 1e-6, 1e-6),
        box_size_m=2e-6,
        init_pos=(2e-6, 2e-6, 2e-6),
    )
    raw_big["model"]["operators"][0]["ports"][0]["footprint"]["size_m"] = 5e-6
    with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
        parse_spec(raw_big)

    # 7b. prod(box_span_xyz) > MAX_BOX_STENCIL_SIZE (8x8x9 = 576 > 512) -> INVALID_GRID
    raw_span = _make_box_world_raw(
        grid_shape=(12, 12, 12),
        spacing_m=(1e-6, 1e-6, 1e-6),
        box_size_m=2e-6,
        init_pos=(6e-6, 6e-6, 6e-6),
    )
    raw_span["model"]["operators"][0]["ports"][0]["footprint"]["size_m"] = [7e-6, 7e-6, 8e-6]
    raw_span["model"]["extracellular"][0]["volume_pL"] = 1e15 * 7e-6 * 7e-6 * 8e-6
    with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
        parse_spec(raw_span)

    # 7c. node.volume_pL != V_contact (e.g., passing V_vox = 1e-3 instead of 8e-3) ->
    # PORT_VOLUME_MISMATCH
    raw_vmis = _make_box_world_raw(
        grid_shape=(6, 6, 6),
        spacing_m=(1e-6, 1e-6, 1e-6),
        box_size_m=2e-6,
        init_pos=(3e-6, 3e-6, 3e-6),
        port_vol_scale=0.125,
    )
    with pytest.raises(ConfigError, match=cfe.PORT_VOLUME_MISMATCH):
        parse_spec(raw_vmis)

    # 7d. initial_position_m within L/2 of non-periodic wall -> TRAJECTORY_OOB
    raw_oob_init = _make_box_world_raw(
        grid_shape=(6, 6, 6),
        spacing_m=(1e-6, 1e-6, 1e-6),
        box_size_m=2e-6,
        init_pos=(3e-6, 3e-6, 3e-6),
        bc_x="neumann",
    )
    raw_oob_init["model"]["operators"][0]["ports"][0]["initial_position_m"] = [0.5e-6, 3e-6, 3e-6]
    with pytest.raises(ConfigError, match=cfe.TRAJECTORY_OOB):
        parse_spec(raw_oob_init)

    # 7e. waypoint within L/2 of non-periodic wall -> TRAJECTORY_OOB (but admitted on periodic
    # axis!)
    raw_oob_wp = _make_box_world_raw(
        grid_shape=(6, 6, 6),
        spacing_m=(1e-6, 1e-6, 1e-6),
        box_size_m=2e-6,
        init_pos=(3e-6, 3e-6, 3e-6),
        bc_x="neumann",
        waypoints=[
            {"time": 0.0, "position_m": [3e-6, 3e-6, 3e-6]},
            {"time": 2e-2, "position_m": [5.5e-6, 3e-6, 3e-6]},
        ],
    )
    with pytest.raises(ConfigError, match=cfe.TRAJECTORY_OOB):
        parse_spec(raw_oob_wp)
    raw_per_wp = _make_box_world_raw(
        grid_shape=(6, 6, 6),
        spacing_m=(1e-6, 1e-6, 1e-6),
        box_size_m=2e-6,
        init_pos=(3e-6, 3e-6, 3e-6),
        bc_x="periodic",
        waypoints=[
            {"time": 0.0, "position_m": [3e-6, 3e-6, 3e-6]},
            {"time": 2e-2, "position_m": [5.5e-6, 3e-6, 3e-6]},
        ],
    )
    parse_spec(raw_per_wp)  # periodic x admits center at 5.5 um

    # 7f. initial_amount_fmol != V_contact * C_sample -> INITIAL_STAGE_MISMATCH
    raw_stmis = _make_box_world_raw(
        grid_shape=(6, 6, 6),
        spacing_m=(1e-6, 1e-6, 1e-6),
        box_size_m=2e-6,
        init_pos=(3e-6, 3e-6, 3e-6),
        port_stage_scale=0.5,
    )
    with pytest.raises(ConfigError, match=cfe.INITIAL_STAGE_MISMATCH):
        sp_stmis = parse_spec(raw_stmis)
        get_model(sp_stmis.model).initial_values(sp_stmis)

    # Non-dyadic dx boundary alignment (where x * (1 / dx) differs from IEEE x / dx by 1 ULP).
    nd_dx = np.array([3e-6, 0.49e-6, 1.1e-6], dtype=np.float64)
    nd_sz = np.array([[6e-6, 0.98e-6, 2.2e-6]], dtype=np.float64)
    nd_pos = np.array([[14.0 * 3e-6, 12.0 * 0.49e-6, 2.2e-6]], dtype=np.float64)
    nd_per = np.array([True, True, False], dtype=bool)
    nd_kinds = np.array([cg.FOOTPRINT_BOX], dtype=np.int64)
    nd_sig = np.ones(1, dtype=np.float64)
    idx_nd_np, w_nd_np = cg.compute_stencils(
        nd_pos,
        low,
        nd_dx,
        (16, 16, 4),
        nd_per,
        nd_kinds,
        nd_sig,
        27,
        box_sizes_m=nd_sz,
        box_span_xyz=(3, 3, 3),
        xp=np,
    )
    j_nd = jax.jit(
        lambda p, d, pr, s: cg.compute_stencils(
            p,
            jnp.asarray(low),
            d,
            (16, 16, 4),
            pr,
            jnp.asarray(nd_kinds),
            jnp.asarray(nd_sig),
            27,
            box_sizes_m=s,
            box_span_xyz=(3, 3, 3),
            xp=jnp,
        )
    )
    idx_nd_jx, w_nd_jx = j_nd(
        jnp.asarray(nd_pos), jnp.asarray(nd_dx), jnp.asarray(nd_per), jnp.asarray(nd_sz)
    )
    assert np.array_equal(idx_nd_np, np.asarray(idx_nd_jx))
    assert np.allclose(w_nd_np, np.asarray(w_nd_jx), rtol=0.0, atol=1e-15)

    # Partial jax.vmap over pos_m with unbatched dx_m preserves IEEE 754 division.
    v_nd = jax.jit(
        jax.vmap(
            lambda p, d, pr, s: cg.compute_stencils(
                p,
                jnp.asarray(low),
                d,
                (16, 16, 4),
                pr,
                jnp.asarray(nd_kinds),
                jnp.asarray(nd_sig),
                27,
                box_sizes_m=s,
                box_span_xyz=(3, 3, 3),
                xp=jnp,
            ),
            in_axes=(0, None, None, None),
        )
    )
    idx_nd_v, w_nd_v = v_nd(
        jnp.stack([jnp.asarray(nd_pos), jnp.asarray(nd_pos)]),
        jnp.asarray(nd_dx),
        jnp.asarray(nd_per),
        jnp.asarray(nd_sz),
    )
    assert np.array_equal(np.asarray(idx_nd_v)[0], idx_nd_np)
    assert np.array_equal(np.asarray(w_nd_v)[0], w_nd_np)

    # 9. External review Finding 2 (High): exact touching faces have 0.0 spurious overlap while
    #    a genuine -1 ULP penetration still produces positive overlap (NumPy == jax.jit, total &
    #    increment). Two 1.6x2x2 um boxes at x=1.2 um ([0.4, 2.0]) and a third at x=2.8 um
    #    ([2.0, 3.6]) on a 1 um uniform 2 mM grid (V_contact = 6.4e-3 pL -> 0.0128 fmol).
    eps64 = float(np.finfo(float).eps)
    sz_f2 = np.tile(np.array([[1.6e-6, 2.0e-6, 2.0e-6]], dtype=np.float64), (3, 1))
    v_c_f2 = cg.PL_PER_M3 * 1.6e-6 * 2.0e-6 * 2.0e-6
    v_vox_f2 = cg.PL_PER_M3 * 1e-6 * 1e-6 * 1e-6
    rho_f2 = np.full(3, v_c_f2 / v_vox_f2, dtype=np.float64)
    g_f2_tot = np.full((1, 4, 4, 6), 2.0e-3, dtype=np.float64)
    nb_f2 = np.array([1.5e-3], dtype=np.float64)
    dg_f2 = g_f2_tot - nb_f2[:, None, None, None]

    def _f2_kernel(pos_a):
        idx_k, w_k = cg.compute_stencils(
            pos_a,
            jnp.zeros(3, dtype=jnp.float64),
            jnp.full(3, 1e-6, dtype=jnp.float64),
            (6, 4, 4),
            jnp.zeros(3, dtype=bool),
            jnp.full(3, cg.FOOTPRINT_BOX, dtype=jnp.int64),
            jnp.ones(3, dtype=jnp.float64),
            27,
            box_sizes_m=jnp.asarray(sz_f2),
            box_span_xyz=(3, 3, 3),
            xp=jnp,
        )
        sig_k, _ = cg.compute_overlap_partitions(
            idx_k, w_k, 6 * 4 * 4, volume_ratios=jnp.asarray(rho_f2), xp=jnp
        )
        st_tot_k = cg.sample_ports_partitioned(
            jnp.asarray(g_f2_tot), idx_k, w_k, sig_k, volume_ratios=jnp.asarray(rho_f2), xp=jnp
        )
        st_inc_k, _ = cg.sample_ports_partitioned_increment(
            jnp.asarray(dg_f2),
            jnp.asarray(nb_f2),
            idx_k,
            w_k,
            sig_k,
            volume_ratios=jnp.asarray(rho_f2),
            xp=jnp,
        )
        return idx_k, w_k, sig_k, st_tot_k, st_inc_k

    j_f2_ker = jax.jit(_f2_kernel)
    for x3_val, expect_overlap in (
        (2.8e-6, False),
        (float(np.nextafter(2.8e-6, -np.inf)), True),
        (float(np.nextafter(2.8e-6, np.inf)), False),
    ):
        pos_f2 = np.array(
            [[1.2e-6, 1.0e-6, 1.0e-6], [1.2e-6, 1.0e-6, 1.0e-6], [x3_val, 1.0e-6, 1.0e-6]],
            dtype=np.float64,
        )
        idx_2j, w_2j, sig_2j, tot_2j, inc_2j = j_f2_ker(jnp.asarray(pos_f2))
        for st_f2 in (cfe.STORAGE_TOTAL, cfe.STORAGE_INCREMENT):
            raw_f2 = _make_box_world_raw(
                grid_shape=(6, 4, 4),
                spacing_m=(1e-6, 1e-6, 1e-6),
                box_size_m=[1.6e-6, 2.0e-6, 2.0e-6],
                c_cell=2.0,
                c_grid_init={"form": "uniform", "concentration_mM": 2.0},
                init_pos=(1.2e-6, 1.0e-6, 1.0e-6),
                overlap_mode=cfe.OVERLAP_PARTITIONED,
                storage_mode=st_f2,
                extra_ports=[
                    {
                        "id": "p1",
                        "outside_node": "port_1",
                        "initial_position_m": [1.2e-6, 1.0e-6, 1.0e-6],
                    },
                    {
                        "id": "p2",
                        "outside_node": "port_2",
                        "initial_position_m": [x3_val, 1.0e-6, 1.0e-6],
                    },
                ],
            )
            sp_f2 = parse_spec(raw_f2)
            m_f2 = get_model(sp_f2.model)
            st_f2_0, p_f2 = m_f2.initial_values(sp_f2)
            ctrl_f2 = m_f2.CONTROL_TYPE(*(np.asarray(v)[0] for v in control_values(sp_f2, [0.0])))
            op_f2 = next(o for o in m_f2.operators if o.LAW_ID == cfe.LAW_ID)
            ev_f2_np, ok_f2_np = op_f2.event(st_f2_0, ctrl_f2, p_f2, xp=np)
            assert bool(ok_f2_np)
            idx_f2 = np.asarray(ev_f2_np.field_anchored_voxels)
            w_f2 = np.asarray(ev_f2_np.field_anchored_weights)
            sig_f2 = np.asarray(ev_f2_np.field_stage_volume_scale)
            assert np.array_equal(idx_f2, np.asarray(idx_2j))
            assert np.array_equal(w_f2, np.asarray(w_2j))
            assert np.array_equal(sig_f2, np.asarray(sig_2j))
            w_b3_x1 = float(np.sum(w_f2[2, (idx_f2[2] % 6) == 1]))
            staged_b3 = float(np.asarray(ev_f2_np.field_stage_in_amount_fmol)[0, 2])
            staged_2j = float(np.asarray(tot_2j if st_f2 == cfe.STORAGE_TOTAL else inc_2j)[0, 2])
            if expect_overlap:
                assert w_b3_x1 > 0.0
                assert np.allclose(sig_f2, [0.5, 0.5, 0.5], rtol=1e-13, atol=0.0)
                assert np.isclose(staged_b3, 0.0064, rtol=1e-13, atol=0.0)
                assert np.isclose(staged_2j, 0.0064, rtol=1e-13, atol=0.0)
            else:
                assert w_b3_x1 == 0.0
                assert np.allclose(sig_f2, [0.5, 0.5, 1.0], rtol=1e-13, atol=0.0)
                assert np.isclose(staged_b3, 0.0128, rtol=1e-13, atol=0.0)
                assert np.isclose(staged_2j, 0.0128, rtol=1e-13, atol=0.0)

    # 10. External review Finding 3 (Medium): translating a 2 um cube by 100..10000 grid cells
    #     on a 1 um uniform 2 mM grid preserves f_max - 1 <= 2 ULPs and accepts valid zero-transfer
    #     steps on both total and increment storage (host NumPy and compiled CPU JAX).
    rho_f3 = jnp.array([8.0], dtype=jnp.float64)
    g_f3_j = jnp.full((1, 4, 4, 10040), 2.0e-3, dtype=jnp.float64)
    nb_f3_j = jnp.array([2.0e-3], dtype=jnp.float64)
    dg_f3_j = jnp.zeros((1, 4, 4, 10040), dtype=jnp.float64)

    def _f3_kernel(p_arr):
        idx_k, w_k = cg.compute_stencils(
            p_arr,
            jnp.zeros(3, dtype=jnp.float64),
            jnp.full(3, 1e-6, dtype=jnp.float64),
            (10040, 4, 4),
            jnp.zeros(3, dtype=bool),
            jnp.array([cg.FOOTPRINT_BOX], dtype=jnp.int64),
            jnp.ones(1, dtype=jnp.float64),
            27,
            box_sizes_m=jnp.full((1, 3), 2e-6, dtype=jnp.float64),
            box_span_xyz=(3, 3, 3),
            xp=jnp,
        )
        n_in_k = cg.sample_ports(g_f3_j, idx_k, w_k, volume_ratios=rho_f3, xp=jnp)
        _, _, _, _, ok_tot_k = cg.unstage_ports(
            g_f3_j, idx_k, w_k, n_in_k, n_in_k, 1e-3, 310.0, volume_ratios=rho_f3, xp=jnp
        )
        _, _, _, _, ok_inc_k = cg.unstage_ports_increment(
            dg_f3_j,
            nb_f3_j,
            idx_k,
            w_k,
            n_in_k,
            jnp.zeros_like(n_in_k),
            1e-3,
            310.0,
            volume_ratios=rho_f3,
            xp=jnp,
        )
        return idx_k, w_k, ok_tot_k, ok_inc_k

    j_f3_ker = jax.jit(_f3_kernel)
    for x_um in (27.2, 127.2, 127.5, 1027.2, 10027.2):
        p_f3 = np.array([[x_um * 1e-6, 2.0e-6, 2.0e-6]], dtype=np.float64)
        idx_3np, w_3np = cg.compute_stencils(
            p_f3,
            low,
            dx1,
            (10040, 4, 4),
            per_f,
            np.array([cg.FOOTPRINT_BOX], dtype=np.int64),
            np.ones(1),
            27,
            box_sizes_m=np.full((1, 3), 2e-6),
            box_span_xyz=(3, 3, 3),
            xp=np,
        )
        idx_3jx, w_3jx, ok_3tot_jx, ok_3inc_jx = j_f3_ker(jnp.asarray(p_f3))
        assert bool(ok_3tot_jx) and bool(ok_3inc_jx)
        assert np.array_equal(idx_3np, np.asarray(idx_3jx))
        assert np.array_equal(w_3np, np.asarray(w_3jx))
        assert abs(float(np.sum(w_3np[0])) - 1.0) <= 2.0 * eps64
        assert float(np.max(8.0 * w_3np[0])) - 1.0 <= 2.0 * eps64
    for st_f3 in (cfe.STORAGE_TOTAL, cfe.STORAGE_INCREMENT):
        for x_um in (27.2, 127.2, 127.5, 1027.2, 10027.2):
            nx_f3 = int(x_um) + 5
            raw_f3 = _make_box_world_raw(
                grid_shape=(nx_f3, 4, 4),
                spacing_m=(1e-6, 1e-6, 1e-6),
                box_size_m=2.0e-6,
                c_cell=2.0,
                c_grid_init={"form": "uniform", "concentration_mM": 2.0},
                init_pos=(x_um * 1e-6, 2.0e-6, 2.0e-6),
                diffusivity=0.0,
                permeability=1e-7,
                k_exch=1,
                dt=1e-2,
                end=1e-2,
                overlap_mode=cfe.OVERLAP_DISJOINT,
                storage_mode=st_f3,
            )
            sp_f3 = parse_spec(raw_f3)
            m_f3 = get_model(sp_f3.model)
            st_f3_0, p_f3_l = m_f3.initial_values(sp_f3)
            ctrl_f3 = m_f3.CONTROL_TYPE(*(np.asarray(v)[0] for v in control_values(sp_f3, [0.0])))
            op_f3 = next(o for o in m_f3.operators if o.LAW_ID == cfe.LAW_ID)
            s1_np, o1_np = op_f3.event(st_f3_0, ctrl_f3, p_f3_l, xp=np)
            s2_np, o2_np = op_f3.half_step(s1_np, 0.005, ctrl_f3, p_f3_l, xp=np)
            s3_np, o3_np = op_f3.half_step(s2_np, 0.005, ctrl_f3, p_f3_l, xp=np)
            assert bool(o1_np) and bool(o2_np) and bool(o3_np)
            f_max_3 = float(np.max(8.0 * np.asarray(s1_np.field_anchored_weights)[0]))
            assert f_max_3 - 1.0 <= 2.0 * eps64

    # 11. External review Finding 5 (Medium/Scaling): O(PK log PK) footprints_overlap (including
    #     within-port duplicates, NaN/zero weights, negative indices, and vmap) + skipping
    #     disabled overlap checks in buffered events keeps peak allocation O(PK) (< 2 MiB).
    import tracemalloc

    from cells.laws.electrochemistry import CHARGE_PER_FMOL

    j_ov_chk = jax.jit(lambda i, w: cg.footprints_overlap(i, w, xp=jnp))
    v_ov_chk = jax.jit(jax.vmap(lambda i, w: cg.footprints_overlap(i, w, xp=jnp)))
    for idx_c, w_c, expect_ov in (
        (
            np.array([[5, 5, 5], [6, 6, 7]], dtype=np.int64),
            np.array([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2]]),
            False,
        ),
        (np.array([[5, 6], [5, 7]], dtype=np.int64), np.array([[0.5, 0.5], [0.0, 1.0]]), False),
        (np.array([[5, 6], [5, 7]], dtype=np.int64), np.array([[0.5, 0.5], [np.nan, 1.0]]), False),
        (np.array([[5, 6], [5, 7]], dtype=np.int64), np.array([[0.5, 0.5], [0.5, 0.5]]), True),
        (np.array([[-3, -1], [-2, -1]], dtype=np.int64), np.array([[0.5, 0.5], [0.5, 0.5]]), True),
    ):
        assert bool(cg.footprints_overlap(idx_c, w_c, xp=np)) is expect_ov
        assert bool(j_ov_chk(jnp.asarray(idx_c), jnp.asarray(w_c))) is expect_ov
    assert np.array_equal(
        np.asarray(
            v_ov_chk(
                jnp.array([[[0, 1], [2, 3]], [[0, 1], [1, 3]]], dtype=jnp.int64),
                jnp.ones((2, 2, 2), dtype=jnp.float64),
            )
        ),
        [False, True],
    )
    for p_mem, cap_mb in ((8, 1.0), (32, 2.0)):
        idx_m = np.arange(p_mem * 512, dtype=np.int64).reshape(p_mem, 512)
        w_m = np.full((p_mem, 512), 1.0 / 512.0, dtype=np.float64)
        tracemalloc.start()
        ov_m = bool(cg.footprints_overlap(idx_m, w_m, xp=np))
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert not ov_m
        assert peak_b < cap_mb * 1024 * 1024

    pos_b8 = [
        [4.0e-6 + (i % 2) * 8.0e-6, 4.0e-6 + ((i // 2) % 2) * 8.0e-6, 4.0e-6 + (i // 4) * 8.0e-6]
        for i in range(8)
    ]
    raw_b8 = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=False,
        n_cells=8,
        overlap_mode=cfe.OVERLAP_PARTITIONED,
        grid_shape=(16, 16, 16),
        spacing_m=(1e-6, 1e-6, 1e-6),
        d_h=0.0,
        d_b=0.0,
        leak_perm=1e-6,
        with_rotor=False,
        k_exch=1,
        dt=1e-3,
        n_steps=1,
        initial_positions=pos_b8,
    )
    v_c7 = 1e15 * (7.0e-6**3)
    val_b8 = {s["id"]: s["valence"] for s in raw_b8["model"]["species"]}
    for ext_b8 in raw_b8["model"]["extracellular"]:
        old_ve8 = float(ext_b8["volume_pL"])
        ext_b8["volume_pL"] = v_c7
        ext_b8["initial_amount_fmol"] = {
            k: v * (v_c7 / old_ve8) for k, v in ext_b8["initial_amount_fmol"].items()
        }
        q_ext8 = float(ext_b8["initial_charge_C"]) / CHARGE_PER_FMOL
        ext_b8["fixed_charge_equivalent_fmol"] = q_ext8 - sum(
            val_b8[s] * ext_b8["initial_amount_fmol"][s] for s in val_b8
        )
    cfe_b8 = next(o for o in raw_b8["model"]["operators"] if o["law"] == cfe.LAW_ID)
    for pt_b8 in cfe_b8["ports"]:
        pt_b8["footprint"] = {"law": "box", "size_m": 7.0e-6}
    for st_b8_mode in (cfe.STORAGE_TOTAL, cfe.STORAGE_INCREMENT):
        cfe_b8["grid"]["storage_mode"] = st_b8_mode
        sp_b8 = parse_spec(raw_b8)
        m_b8 = get_model(sp_b8.model)
        st_b8, p_b8 = m_b8.initial_values(sp_b8)
        ctrl_b8 = m_b8.CONTROL_TYPE(*(np.asarray(v)[0] for v in control_values(sp_b8, [0.0])))
        op_b8 = next(o for o in m_b8.operators if o.LAW_ID == cfe.LAW_ID)
        assert st_b8.field_anchored_voxels.shape == (8, 512)
        for enforce_flag in (False, True):
            p_cur8 = p_b8._replace(field_enforce_disjoint=np.asarray(enforce_flag, dtype=bool))
            tracemalloc.start()
            _, ok_b8 = op_b8.event(st_b8, ctrl_b8, p_cur8, xp=np)
            _, peak_b8 = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            assert bool(ok_b8)
            assert peak_b8 < 2.0 * 1024 * 1024
    # Overlapping ports refused when field_enforce_disjoint=True, admitted when False (NP & JIT)
    # on a compact P=2 buffered world so Tier-1 compilation stays < 3 s.
    raw_b2 = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=False,
        n_cells=2,
        overlap_mode=cfe.OVERLAP_PARTITIONED,
        grid_shape=(4, 4, 4),
        spacing_m=(1e-6, 1e-6, 1e-6),
        d_h=0.0,
        d_b=0.0,
        leak_perm=1e-6,
        with_rotor=False,
        k_exch=1,
        dt=1e-3,
        n_steps=1,
        initial_positions=[[1.5e-6, 2.0e-6, 2.0e-6], [2.5e-6, 2.0e-6, 2.0e-6]],
    )
    sp_b2 = parse_spec(raw_b2)
    m_b2 = get_model(sp_b2.model)
    st_b2, p_b2 = m_b2.initial_values(sp_b2)
    ctrl_b2 = m_b2.CONTROL_TYPE(*(np.asarray(v)[0] for v in control_values(sp_b2, [0.0])))
    ctrl_b2_ov = ctrl_b2._replace(
        field_port_anchor_position_m=np.tile(np.array([[1.5e-6, 2.0e-6, 2.0e-6]]), (2, 1))
    )
    op_b2 = next(o for o in m_b2.operators if o.LAW_ID == cfe.LAW_ID)
    j_ev_b2 = jax.jit(lambda s, c, p_: op_b2.event(s, c, p_, xp=jnp))
    for enforce_flag, expect_ok in ((False, True), (True, False)):
        p_cur2 = p_b2._replace(field_enforce_disjoint=np.asarray(enforce_flag, dtype=bool))
        _, ok_ov_np = op_b2.event(st_b2, ctrl_b2_ov, p_cur2, xp=np)
        _, ok_ov_jx = j_ev_b2(st_b2, ctrl_b2_ov, p_cur2)
        assert bool(ok_ov_np) is expect_ok and bool(ok_ov_jx) is expect_ok
