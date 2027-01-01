"""Compiled CPU JAX jit+vmap half-step parity regression for all six constitutive kinetic
modifiers across five (motor_cw, external_signals) configurations.

Split out of tests/unit/test_species_reactions_halfstep.py (Test 24 vmap half_step block).
"""

from types import SimpleNamespace

import numpy as np

from tests.unit.test_species_reactions_halfstep import control
from tests.unit.test_species_reactions_halfstep_jax import _build_six_modifiers_world


def test_fr89_all_six_constitutive_modifiers_jax_vmap_halfstep():
    """Compiled JAX jit+vmap over 5 (motor_cw, external_signals) configurations matches
    NumPy half_step and refuses non-binary motor_cw."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    _spec, _model, op, state, p, n_routes, m_all, *_ = _build_six_modifiers_world()
    h = 0.002
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        st_np, _ok_np = op.half_step(state, h, control(m_all), p, xp=np)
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
