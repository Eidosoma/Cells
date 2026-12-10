"""Compare the registered assembly readout with a traversal of the active bonds."""

import json

import jax
import jax.numpy as jnp
import numpy as np

from cells.assembly.graph import EDGES, FULL, RING
from cells.assembly_pool import engine, observables
from cells.assembly_pool.spec import FULL_BONDS
from tests.unit.test_assembly_pool import connected_assemblies, driving_pools, ring

LAW = "cells.assembly_observable.root_component_has_cycle@1"


def run():
    law = observables.resolve(LAW)
    pool = driving_pools()[0]
    engine.validate_state(pool, engine.initial_state(pool))
    # Every unordered endpoint pair in the native layout has one distinct bit.
    assert len(EDGES) == len(set(EDGES)) == 30
    assert all(0 <= a < b < 20 for a, b in EDGES)
    examples = sorted(connected_assemblies(7))
    # The complete graph layout also exercises the highest occupied and bond slots.
    examples.extend(((FULL, FULL_BONDS), (FULL, FULL_BONDS ^ 1)))
    vertices, bonds = np.asarray(examples, dtype=np.uint32).T
    assert all(engine._graph_valid(v, b, 10) for v, b in examples)
    # Union-find checks whether the ends of an added bond were already connected.
    expected = np.array([ring(v, b) for v, b in examples])
    compiled = jax.jit(lambda v, b: law.evaluate(v, b, xp=jnp))
    for actual in (law.evaluate(vertices, bonds, xp=np), compiled(vertices, bonds)):
        np.testing.assert_array_equal(actual, expected)
    e, v = np.bitwise_count(bonds), np.bitwise_count(vertices)
    threshold_errors = int(np.count_nonzero((e > v) != expected))
    assert threshold_errors > 0
    # One isolated site plus a pentagon: E < V despite a genuine cycle.
    polygon = list(zip(RING, RING[1:] + RING[:1], strict=True))
    ring_bonds = sum(1 << EDGES.index(tuple(sorted(edge))) for edge in polygon)
    occupied = 1 | sum(1 << i for i in RING)
    assert ring(occupied, ring_bonds) and not engine._graph_valid(occupied, ring_bonds, 10)
    assert int(compiled(np.uint32(occupied), np.uint32(ring_bonds))) == 0
    return {
        "model": "cells.model.finite_bond_assembly@1",
        "law": LAW,
        "connected_compared": len(expected),
        "cyclic": int(expected.sum()),
        "acyclic": int((~expected).sum()),
        "misses_if_strict_threshold": threshold_errors,
        "outside_domain": {
            "sites": occupied.bit_count(),
            "bonds": ring_bonds.bit_count(),
            "cycle_by_traversal": True,
            "count_index": 0,
            "accepted_by_graph_check": False,
        },
    }


if __name__ == "__main__":
    assert jax.default_backend() == "cpu"
    print(json.dumps(run(), indent=2, allow_nan=False))
