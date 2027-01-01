"""Tier-2 compiled CPU JAX regression for D543 physical-contact box boundary alignment
(adjacent 2 um boxes across 2 um/1 um grids, periodic & neumann walls, total & increment).

Split out of tests/unit/test_species_exchange.py (Test 22 Section 8 adjacent-box parity).
"""

import numpy as np

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import parse_spec
from cells.registry.models import get_model
from tests.unit.test_species_exchange import _make_box_world_raw


def test_physical_contact_box_d543_adjacent_boundary_parity():
    """D543 regression: compiled CPU jax.jit vs NumPy parity for exact voxel-boundary-aligned
    adjacent 2 um boxes across 2 um & 1 um grids, periodic & neumann x-walls, total & increment
    storage."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    from cells.operators import continuum_field_exchange as cfe

    # 8. D543 regression: compiled CPU jax.jit vs NumPy parity for exact voxel-boundary-aligned
    # adjacent 2 um boxes across 2 um & 1 um grids, periodic & neumann x-walls, total & increment
    # storage (catches XLA reciprocal-division + fusion-split FMA contraction on u_a = u_c - h_d).
    for step in (2, 1):
        expected_support = (2 // step) ** 3
        for mode in (cfe.STORAGE_TOTAL, cfe.STORAGE_INCREMENT):
            compiled_ev = None
            for wall in ("periodic", "neumann"):
                raw_adj = _make_box_world_raw(
                    grid_shape=(4 // step,) * 3,
                    spacing_m=(step * 1e-6,) * 3,
                    c_grid_init={
                        "form": "linear_gradient",
                        "base_mM": 0.5,
                        "gradient_mM_per_m": [5e5, 0.0, 0.0],
                    },
                    bc_x=wall,
                    box_size_m=2e-6,
                    init_pos=(1e-6,) * 3,
                    overlap_mode=cfe.OVERLAP_PARTITIONED,
                    storage_mode=mode,
                    extra_ports=[
                        {
                            "id": "p1",
                            "outside_node": "port_1",
                            "initial_position_m": [3e-6, 1e-6, 1e-6],
                        }
                    ],
                )
                sp_adj = parse_spec(raw_adj)
                m_adj = get_model(sp_adj.model)
                st_adj, p_adj = m_adj.initial_values(sp_adj)
                ctrl_adj = m_adj.CONTROL_TYPE(
                    *(np.asarray(v)[0] for v in control_values(sp_adj, [0.0]))
                )
                op_adj = next(o for o in m_adj.operators if o.LAW_ID == cfe.LAW_ID)
                if compiled_ev is None:
                    compiled_ev = jax.jit(lambda s, c, p_, _op=op_adj: _op.event(s, c, p_, xp=jnp))
                np_after, ok_np = op_adj.event(st_adj, ctrl_adj, p_adj, xp=np)
                jx_after, ok_jx = compiled_ev(st_adj, ctrl_adj, p_adj)
                assert bool(ok_np) and bool(ok_jx)
                idx_np_ev = np.asarray(np_after.field_anchored_voxels)
                idx_jx_ev = np.asarray(jx_after.field_anchored_voxels)
                w_np_ev = np.asarray(np_after.field_anchored_weights)
                w_jx_ev = np.asarray(jx_after.field_anchored_weights)
                assert np.array_equal(idx_np_ev, idx_jx_ev)
                assert np.allclose(w_np_ev, w_jx_ev, rtol=0.0, atol=1e-15)
                assert np.all(np.count_nonzero(w_jx_ev, axis=1) == expected_support)
                assert np.allclose(
                    np.asarray(jx_after.field_stage_volume_scale), [1.0, 1.0], rtol=1e-14, atol=0.0
                )
                assert np.allclose(
                    np.asarray(jx_after.field_sampled_concentration_mM)[0],
                    [1.0, 2.0],
                    rtol=1e-14,
                    atol=0.0,
                )
                assert np.allclose(
                    np.asarray(jx_after.field_stage_in_amount_fmol)[0],
                    [0.008, 0.016],
                    rtol=1e-14,
                    atol=0.0,
                )
