"""Tier-2 compiled CPU JAX regression for External Review Finding 1: complete 20 ms
simulation of two adjacent 2 um cubes across periodic/reflecting walls and uptake/release.

Split out of tests/unit/test_species_exchange.py (Test 24 Section 8).
"""

import numpy as np

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import parse_spec
from cells.registry.models import get_model
from tests.unit.test_continuum_field_exchange_box_mesh_compiled import _run_coupled_host
from tests.unit.test_species_exchange import _make_box_world_raw


def test_physical_contact_box_finding1_20ms_compiled_parity():
    """External review Finding 1 complete 20 ms simulation regression: two adjacent 2 um
    cubes on a 2 um grid across uncompiled NumPy host and one shared compiled CPU JAX
    stepper (periodic + reflecting for both release and uptake)."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    from cells.operators import continuum_field_exchange as cfe

    # 8. External review Finding 1 complete 20 ms simulation regression: two adjacent 2 um cubes
    #    on a 2 um grid (nx=2, 4 um periodic/reflecting x, 1 mM left & 2 mM right, D=0, passive
    #    neutral exchange for 20 ms) across uncompiled NumPy host and one shared compiled CPU JAX
    #    stepper (periodic + reflecting for both 1.5 mM release -9.888e-6 fmol and 0.5 mM uptake
    #    +9.888e-6 fmol).
    def _f1_spec(c_cell_v, bc_x_v):
        return parse_spec(
            _make_box_world_raw(
                grid_shape=(2, 2, 2),
                spacing_m=(2e-6, 2e-6, 2e-6),
                c_cell=c_cell_v,
                c_grid_init={
                    "form": "linear_gradient",
                    "base_mM": 0.5,
                    "gradient_mM_per_m": [5e5, 0.0, 0.0],
                },
                bc_x=bc_x_v,
                box_size_m=2e-6,
                init_pos=(1e-6, 1e-6, 1e-6),
                diffusivity=0.0,
                permeability=1e-7,
                k_exch=1,
                dt=1e-2,
                end=2e-2,
                overlap_mode=cfe.OVERLAP_PARTITIONED,
                storage_mode=cfe.STORAGE_TOTAL,
                extra_ports=[
                    {
                        "id": "p1",
                        "outside_node": "port_1",
                        "initial_position_m": [3e-6, 1e-6, 1e-6],
                    }
                ],
            )
        )

    sp_f1_proto = _f1_spec(1.5, "periodic")
    m_f1 = get_model(sp_f1_proto.model)
    dt_f1 = float(sp_f1_proto.execution.dt)

    def _f1_compiled_step(s, c, p_):
        cur = s
        ok_all = jnp.asarray(True)
        for op in m_f1.events:
            cur, ok_e = op.event(cur, c, p_, xp=jnp)
            ok_all = ok_all & ok_e
        for op in m_f1.splits:
            cur, ok_h1 = m_f1._half_step(op, cur, 0.5 * dt_f1, c, p_, xp=jnp)
            ok_all = ok_all & ok_h1
        moved, ok_in = m_f1.inner.imex_step(
            m_f1.inner.inner_state(cur),
            dt_f1,
            m_f1.control_view(c, cur, p_, xp=jnp),
            m_f1.view(p_, cur, xp=jnp),
            xp=jnp,
        )
        ok_all = ok_all & ok_in
        cur = cur._replace(**moved._asdict())
        for op in reversed(m_f1.splits):
            cur, ok_h2 = m_f1._half_step(op, cur, 0.5 * dt_f1, c, p_, xp=jnp)
            ok_all = ok_all & ok_h2
        return cur, ok_all

    # Single XLA compile reused across (1.5, 0.5 mM) x (periodic, neumann) full 20 ms runs.
    f1_step_jit = jax.jit(_f1_compiled_step)

    for c_cell_f1, exp_deb_f1 in ((1.5, -9.888131e-6), (0.5, +9.888131e-6)):
        ref_hist = None
        for mode_name, bc_x_f1, run_kind in (
            ("numpy_periodic", "periodic", "host"),
            ("numpy_neumann", "neumann", "host"),
            ("compiled_periodic", "periodic", "jit"),
            ("compiled_neumann", "neumann", "jit"),
        ):
            sp_f1 = _f1_spec(c_cell_f1, bc_x_f1)
            if run_kind == "host":
                h_f1 = _run_coupled_host(sp_f1).history
            else:
                st_f1, p_f1 = m_f1.initial_values(sp_f1)
                ctrls_f1 = control_values(sp_f1, [0.0, 1e-2, 2e-2])
                cur_j = jax.tree.map(jnp.asarray, st_f1)
                p_j = jax.tree.map(jnp.asarray, p_f1)
                rows_f1 = [st_f1]
                for k_f1 in range(2):
                    c_k_j = m_f1.CONTROL_TYPE(*(jnp.asarray(v)[k_f1] for v in ctrls_f1))
                    cur_j, ok_k_j = f1_step_jit(cur_j, c_k_j, p_j)
                    assert bool(ok_k_j), mode_name
                    rows_f1.append(jax.tree.map(np.asarray, cur_j))
                h_f1 = m_f1.STATE_TYPE(
                    *(
                        np.stack([getattr(r, f) for r in rows_f1], axis=0)
                        for f in m_f1.STATE_TYPE._fields
                    )
                )
                m_f1.check_values(h_f1, sp_f1, steps=np.arange(len(rows_f1)), layout=p_f1)
            idx_last = np.asarray(h_f1.field_anchored_voxels)[-1]
            w_last = np.asarray(h_f1.field_anchored_weights)[-1]
            assert idx_last[0, w_last[0] > 0.0].tolist() == [0], mode_name
            assert idx_last[1, w_last[1] > 0.0].tolist() == [1], mode_name
            assert np.allclose(
                np.asarray(h_f1.field_stage_volume_scale)[-1], [1.0, 1.0], rtol=1e-14
            ), mode_name
            assert np.allclose(
                np.asarray(h_f1.field_sampled_concentration_mM)[1, 0], [1.0, 2.0], rtol=1e-14
            ), mode_name
            deb_f1 = float(np.asarray(h_f1.field_debited_fmol)[-1, 0, 0])
            stk0_f1 = float(np.asarray(h_f1.field_amount_fmol)[-1, 0, 0, 0, 0])
            stk1_f1 = float(np.asarray(h_f1.field_amount_fmol)[-1, 0, 0, 0, 1])
            assert np.isclose(deb_f1, exp_deb_f1, rtol=1e-5, atol=0.0), (mode_name, deb_f1)
            assert np.isclose(stk0_f1, 8e-3 - deb_f1, rtol=1e-13, atol=0.0), mode_name
            assert np.isclose(stk1_f1, 16e-3, rtol=1e-14, atol=0.0), mode_name
            if ref_hist is None:
                ref_hist = (deb_f1, stk0_f1)
            else:
                assert np.isclose(deb_f1, ref_hist[0], rtol=1e-12, atol=0.0), mode_name
                assert np.isclose(stk0_f1, ref_hist[1], rtol=1e-13, atol=0.0), mode_name
