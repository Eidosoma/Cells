"""The lift of a flow at a faced node (lr-lift, unlanded; FR-57's arm 6 kind), compiled, by the
runner and under its host checks on every row (docs/LIQUID_ROUTING_DESIGN.md §4.3). An invented
world only (the protocol's first-run rule; its volume ratio VA/VB = 2 against J1's 2/3): a flow
I -> A -> B -> K beside the face A-B under cells.heat.exact_free_energy_heat@1.

- **Second order:** P(h/2), @3's step, P(h/2) against the linear system's exponential at three
  halved steps, each halving dividing the error by about 4.
- **Q = 0:** the diffusion-only twin, every shared field bit for bit, and the router's heats +0.0.

Five compiles, about 75 s on one core. Their reason (D224): no other file runs a flow beside a face
through the runner (the lift's host rows are tests/unit/test_liquid_routing.py's).
"""

import numpy as np
import scipy.linalg

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from tests.unit import test_liquid_routing as t

S = t.S
series, bits = t.series, t.bits


LIFT = dict(volumes=(3.0, 1.5), q=0.3, pa=0.1, inlet_mM=0.05, start_mM=(2.0, 0.1))  # PA: SLOW_FACE.


def lift_world(dt, q=LIFT["q"], router=True):
    """A flow I -> A -> B -> K beside the face A-B under the exact heat, at invented volumes (VA/VB
    = 2, against J1's 2/3: the invented-numbers rule)."""
    start = dict(zip(("A", "B"), LIFT["start_mM"], strict=True))
    raw = t.base(faces=t.SLOW_FACE, dt=dt, end=4.0, concentrations=start)
    raw["model"]["heat_bookings"] = dict(t.EXACT)
    raw["experiment"]["observation_times"] = [0.0, 1.0, 2.0, 3.0, 4.0]
    if not router:
        return raw
    flows = {("I", "A"): q, ("A", "B"): q, ("B", "K"): q}
    return t.routed(raw, flows=flows, inlet_mM={("I", S): LIFT["inlet_mM"]})


def test_a_flow_beside_a_face_is_second_order_and_idle_at_q_zero():
    """The lift (FR-57's arm 6 kind): P(h/2), @3's step, P(h/2) against the linear system's
    exponential at three halved steps, each halving dividing the error by about 4; and Q = 0
    against the diffusion-only twin, every shared field bit for bit and the router's heats +0.0.
    Five compiles."""
    (va, vb), q, pa, x = LIFT["volumes"], LIFT["q"], LIFT["pa"], LIFT["inlet_mM"]
    z = np.zeros((3, 3))
    z[:2, :2] = [[-(q + pa) / va, pa / vb], [(q + pa) / va, -(q + pa) / vb]]
    z[0, 2] = q * x  # The inlet's supply into A, as a third, constant state.
    start = np.array([LIFT["start_mM"][0] * va, LIFT["start_mM"][1] * vb])
    exact = []
    for time in (1.0, 2.0, 3.0, 4.0):
        e = scipy.linalg.expm(z * time)
        exact.append(e[:2, :2] @ start + e[:2, 2])
    errors = []
    for dt in (0.5, 0.25, 0.125):
        spec = parse_spec(lift_world(dt))
        result = run(spec)
        rows = [int(np.flatnonzero(np.asarray(result.times) == s)[0]) for s in (1.0, 2.0, 3.0, 4.0)]
        got = np.stack([series(result, spec, n)[rows] for n in ("A", "B")], axis=1)
        errors.append(float(np.max(np.abs(got - np.asarray(exact)))))
    ratios = errors[0] / errors[1], errors[1] / errors[2]
    assert all(3.6 < r < 4.4 for r in ratios), (errors, ratios)
    twin, idle = (
        run(parse_spec(w)) for w in (lift_world(0.25, router=False), lift_world(0.25, q=0.0))
    )
    shared = set(twin.history._fields) & set(idle.history._fields)
    assert len(shared) > 10
    for name in sorted(shared):
        assert bits(getattr(idle.history, name)) == bits(getattr(twin.history, name)), name
    for name in ("routing_mixing_heat_pJ", "routing_collector_mixing_heat_pJ"):
        heat = np.asarray(getattr(idle.history, name))
        assert not np.any(heat) and not np.any(np.signbit(heat)), name  # +0.0 throughout.
