"""FR-91. Repeated replacement and site uptake in a finite well."""

import json
import math

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import parse_spec
from cells.operators import liquid_routing as routing
from cells.operators import site_occupancy as site
from cells.registry.models import get_model
from tests.unit.test_liquid_routing_wash_form import S, fr91_world

# Seconds and exchanged volume fractions. Sample before replacing.
WASHES = {0.02: 0.75, 0.05: 1.0, 0.08: 0.9}
FEED = 100.0 * 1e-7  # full-well fmol


def world():
    events = [
        dict(
            time=t,
            portions=[
                {"from": "well", "to": "sample", "fraction": f},
                {"from": "buffer", "to": "well", "fraction": f},
            ],
        )
        for t, f in WASHES.items()
    ]
    return parse_spec(fr91_world(events=events))


def reference_interval(y, h):
    """Independent free/bound/cell amounts, with a 100 pL well and 0.05 fmol sites."""

    def delta(q):
        free, bound, _ = q
        x = h * (2000 * free / 100 * (0.05 - bound) - 2 * bound)
        u = h * 3 * bound
        return np.array([-x, x - u, u])

    a = delta(y)
    b = delta(y + a)
    c = delta(y + (a + b) / 4)
    return y + (a + b + 4 * c) / 6


def trial(xp):
    spec = world()
    model = get_model(spec.model)
    s, p = model.initial_values(spec)
    sample = next(o for o in model.events if o.LAW_ID == routing.LAW_ID)
    transfer = next(o for o in model.splits if o.LAW_ID == site.LAW_ID)
    i = list(spec.model.species_ids).index(S)
    w = [c.id for c in spec.model.extracellular].index("well")
    c = [c.id for c in spec.model.cells].index("specimen")
    dt = spec.execution.dt
    times = [round(k * dt, 12) for k in range(round(spec.experiment.end_time / dt))]
    batch = cs.control_values(spec, np.array(times))

    def inventory(st):
        return np.array(
            [
                p.extracellular_amount_reference[i, w] + st.extracellular_amount_increment[i, w],
                p.site_bound_anchor_fmol[0] + st.site_bound_increment_fmol[0],
                p.amount_reference[i, c] + st.amount_increment[i, c],
                st.routing_sink_fmol[i, 0],
                st.routing_inlet_supplied_fmol[i, 0],
            ],
            dtype=float,
        )

    def exchange(st, u, par):
        return sample.event(st, u, par, xp=xp)

    def half(st, u, par):
        return transfer.half_step(st, 0.5 * dt, u, par, xp=xp)

    if xp is jnp:
        exchange, half = jax.jit(exchange), jax.jit(half)
        s, p, batch = jax.tree.map(jnp.asarray, (s, p, batch))

    initial = inventory(s)
    np.testing.assert_allclose(initial, [0.2, 0.03, 1e-5, 0, 0], atol=0, rtol=2e-14)
    ref = initial.copy()
    worst = [0.0, 0.0, 0.0]

    def check(st):
        q = inventory(st)
        assert np.all(q >= 0)
        free_sites = float(p.site_free_anchor_fmol[0] + st.site_free_increment_fmol[0])
        assert free_sites >= 0
        errors = [
            abs(math.fsum([*q[:4], -q[4], *(-initial[:3])])),
            abs(q[1] + free_sites - 0.05),
            float(np.max(abs(q - ref))),
        ]
        worst[:] = list(map(max, worst, errors))
        np.testing.assert_allclose(q, ref, rtol=0, atol=2e-15)
        assert abs(q[2] - initial[2] - float(st.site_internalised_fmol[0])) < 2e-15
        assert abs(q[1] + q[2] - initial[1] - initial[2] - float(st.site_bound_net_fmol[0])) < 2e-15
        return q

    controls = []
    for k, t in enumerate(times):
        u = model.CONTROL_TYPE(*(v[k] for v in batch))
        prev = s
        s, ok = exchange(s, u, p)
        assert ok is None or bool(ok)
        if t in WASHES:
            f = WASHES[t]
            for name in (*site.STATE_AXES, "amount_increment"):
                assert (
                    np.asarray(getattr(prev, name)).tobytes()
                    == np.asarray(getattr(s, name)).tobytes()
                )
            ref[3] += f * ref[0]
            ref[4] += f * FEED
            ref[0] = (1 - f) * ref[0] + f * FEED
            q = check(s)
            controls.append(dict(time_s=t, fraction=f, after_wash_fmol=q.tolist()))
        else:
            check(s)
        for _ in range(2):
            s, ok = half(s, u, p)
            assert bool(ok)
            ref[:3] = reference_interval(ref[:3], dt / 2)
            q = check(s)
        if t in WASHES:
            controls[-1]["free_after_dt_fmol"] = float(q[0])
    assert len(controls) == 3 and max(worst) < 2e-15
    # A complete replacement leaves free ligand at the feed. Subsequent
    # release from occupied sites takes it above a wash-only prediction.
    assert controls[1]["free_after_dt_fmol"] > 10 * FEED
    assert q[2] > initial[2] and q[1] < initial[1]
    return dict(
        order=["well", "bound", "cell", "removed", "supplied"],
        events=controls,
        end_fmol=q.tolist(),
        max_inventory_error_fmol=worst[0],
        max_capacity_error_fmol=worst[1],
        max_state_error_fmol=worst[2],
    )


if __name__ == "__main__":
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        print(
            json.dumps(
                {k: trial(xp) for k, xp in (("numpy", np), ("jax_cpu", jnp))},
                indent=2,
                allow_nan=False,
            )
        )
