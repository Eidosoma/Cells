"""D550 symmetric prefactors. Independent direct-power reference for enabled and closed gates."""

import itertools
import json
import math

import jax
import numpy as np
from saturable_reaction import host, native_rates, route

from cells.operators import species_reactions as sr

DENOMS = ("common_modular", "independent")
CASES = tuple(itertools.product(DENOMS, range(1, 9)))


def build(cw):
    modifiers = [
        dict(kind="power_binding", species="E", reference_mM=0.5, exponent=3),
        dict(
            kind="precursor_renewal",
            precursors=[dict(species="T", scale_mM=3.0, half_saturation_mM=0.5, exponent=2)],
        ),
        dict(
            kind="discrete_motor_gate",
            shaft=0,
            mode="release",
            default_cw=cw,
            cw_access=0.25,
            release_fraction=0.5,
        ),
    ]
    rxns = []
    for i, (denom, m) in enumerate(CASES):
        r = route(f"r{i}", {"A": 1}, {"B": 1}, m=m, denom=denom, km={"A": 0.5, "B": 2.0})
        rxns.append(dict(r, modifiers=modifiers))
    _, _, _, state, p = host(("A", "B", "E", "T"), [1, 1, 1, 1], rxns)
    return sr.node_amounts(state, p, xp=np), native_rates(p)


def score(cw):
    amounts, engines = build(cw)
    rows = []
    for q, e in itertools.product((0.25, 1.0, 4.0), (0.0, 0.25, 1.0)):
        amounts[:4, 0] = [1, q, e, 1.5]
        factor = (e / 0.5) ** 3 * (3 / (1.5 + 0.5)) ** 2 * (0.5 if cw else 0)
        expected = []
        for denom, m in CASES:
            a, b = 3 ** (1 / m), (1 + q / 2) ** (1 / m)
            divisor = a + b - 1 if denom == "common_modular" else a * b
            root = q ** (1 / m)
            f = factor * 2 ** (1 / m) / divisor / math.fsum(root**i for i in range(m))
            expected.append([f * (1 - q), f, f * q, -math.log(q)])
        target = np.array(expected).T
        for name, engine in zip(("numpy", "jax_cpu"), engines, strict=True):
            actual = np.array(engine(amounts, np.ones(len(CASES))))
            np.testing.assert_allclose(actual, target, rtol=3e-13, atol=0)
            net, forward, reverse, affinity = actual
            assert np.all(net * affinity >= 0)
            if factor:
                np.testing.assert_allclose(forward / reverse, 1 / q, rtol=2e-14, atol=0)
            elif q != 1:
                # A closed gate has zero flux even away from the thermodynamic root.
                assert np.all(net == 0) and np.all(affinity != 0)
            rows.append(
                dict(
                    engine=name,
                    cw=cw,
                    q=q,
                    binding_mM=e,
                    factor=factor,
                    max_error=float(np.max(np.abs(actual - target))),
                )
            )
    return rows


if __name__ == "__main__":
    if (
        not __debug__
        or not jax.config.x64_enabled
        or jax.default_backend() != "cpu"
        or jax.config.jax_disable_jit
    ):
        raise RuntimeError("Use JAX CPU float64 with assertions and compilation enabled")
    results = score(0) + score(1)
    print(
        json.dumps(
            dict(passed=len(results) * len(CASES), results=results), indent=2, allow_nan=False
        )
    )
