"""Monoprotic volume work, osmotic pressure and area scaling in the CPU water law."""

import json
from collections import namedtuple
from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.specs import parse_spec
from cells.laws.electrochemistry import R
from cells.operators import osmotic_water as water
from cells.registry.models import get_model
from tests.unit.test_pump_composite_water import _dynamic_area_spec

T = 300.0
Buffer = namedtuple("Buffer", "proton_buffer_rows proton_buffer_member proton_buffer_k_mM")
View = namedtuple("View", "membrane_area")


def endpoint(volume):
    """100-digit direct mixture energy and pressure, not a difference of gauge terms.

    Total ligand 1.5, binder 1, unbound spectator 0.75 and impermeant 0.25 fmol.
    At K=1 mM all standard potentials may be set to zero relative to 1 mM.
    """
    v = Decimal.from_float(volume)
    ligand = Decimal("1.5")
    c = v + 1 - ligand
    h = ((c * c + 4 * v * ligand).sqrt() - c) / (2 * v)
    occupied = h / (1 + h)
    amounts = (v * h, 1 - occupied, occupied, Decimal(".75"), Decimal(".25"))
    rt = Decimal.from_float(R) * Decimal.from_float(T)
    f = sum(n * ((n / v).ln() - 1) for n in amounts)
    return rt * f / 1000, rt * sum(amounts) / v


def reference(volumes):
    with localcontext() as ctx:
        ctx.prec = 100
        f0, _ = endpoint(1.0)
        return np.array([(float(f - f0), float(p)) for f, p in map(endpoint, volumes)]).T


def read(v, xp):
    m = v.shape[0]
    p = Buffer(xp.asarray([0, 1]), xp.ones((1, m), dtype=bool), xp.asarray([1.0]))
    n = xp.broadcast_to(xp.asarray([[1.5], [1.0], [0.75]]), (3, m))
    active = xp.ones(m, dtype=bool)
    imp = xp.full(m, 0.25)
    psi, _, valid = water._buffered_volume_change_pJ(n, xp.ones(m), v, T, imp, active, p, xp=xp)
    pressure, ok = water._buffered_osmotic_pressure_Pa(n, v, T, imp, active, p, xp=xp)
    return psi, pressure, ok & valid


def area_check(xp):
    spec = parse_spec(_dynamic_area_spec([(0.0, 0.0)], [(0.0, 1.0)]))
    _, p = get_model(spec.model).initial_values(spec)

    def ratios(scale):
        view = View(xp.asarray(p.membrane_area) * scale)
        q = water._water_parameters(p, view, xp=xp)
        return q.conductance_pL_per_Pa_s[0] / p.water_conductance_pL_per_Pa_s[0]

    run = ratios if xp is np else jax.jit(ratios)
    factors = [1.0, 1.25, 2.0]
    values = [float(run(xp.asarray(s))) for s in factors]
    np.testing.assert_allclose(values, factors, rtol=1e-13, atol=0.0)
    return values


def main():
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    v = np.array([0.5, 0.875, 1.0, 1.125, 2.0])
    expected = reference(v)
    result = {}
    for label, xp in (("numpy", np), ("jax_cpu", jnp)):
        run = read if xp is np else jax.jit(read, static_argnames=("xp",))
        work, pressure, ok = map(np.asarray, run(xp.asarray(v), xp))
        assert ok.all()
        np.testing.assert_allclose([work, pressure], expected, rtol=1e-12, atol=0.0)
        result[label] = dict(
            work_pJ=work.tolist(),
            pressure_Pa=pressure.tolist(),
            area_conductance_ratios=area_check(xp),
        )
    grad = jax.jit(jax.grad(lambda w: read(w, jnp)[0].sum()))(jnp.asarray(v))
    np.testing.assert_allclose(grad, -1e-3 * expected[1], rtol=1e-12, atol=0.0)
    result.update(
        volumes_pL=v.tolist(),
        expected_work_pJ=expected[0].tolist(),
        expected_pressure_Pa=expected[1].tolist(),
        dwork_dvolume=grad.tolist(),
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
