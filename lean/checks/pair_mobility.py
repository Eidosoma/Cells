"""CPU RPY check. Resolve each mode as a symmetric two-by-two system.

Use SI units and one copy. The oracle evaluates scalar coefficients and
inverse entries as fractions, then applies the common Stokes factor and
a rigid rotation. No quadrature or production linear solve in the oracle.
"""

import json
import math
from fractions import Fraction as F
from itertools import product

import numpy as np

from cells.execution.cuda_fused.rpy_mobility import (
    DenseRpyMobilityCpu,
    RpyConfig,
    RpyMobilityError,
)

LENGTH = 2.0**-20
ETA = 1.0e-3
TOL = 2e-13
FRAMES = (np.eye(3), np.array([[3.0, -4.0, 0.0], [4.0, 3.0, 0.0], [0.0, 0.0, 5.0]]) / 5)
# The first three columns describe a common translation and the last
# two are distinct relative velocities.
JAC = np.block([[np.eye(3), np.eye(3)[:, :2]], [np.eye(3), -np.eye(3)[:, :2]]])
VELOCITY = np.array([1.0, -2.0, 3.0, -1.0, 2.0]) * 1e-6


def channels(a, b, d):
    if d <= a - b:
        return (1 / a,) * 3
    if d <= a + b:
        w = 32 * a * b * d**3
        longitudinal = 1 / a - 2 * (d - a + b) ** 3 * (3 * d + a - b) / w
        transverse = longitudinal - 3 * ((a - b) ** 2 - d**2) ** 2 / w
    else:
        longitudinal = (3 * d**2 - a**2 - b**2) / (2 * d**3)
        transverse = (3 * d**2 + a**2 + b**2) / (4 * d**3)
    return longitudinal, transverse, transverse


def reference(b, d, frame):
    a, b, d = F(1), F(b), F(d)
    scale = 6 * math.pi * ETA * LENGTH
    mobility = np.zeros((6, 6))
    inverse = np.zeros_like(mobility)
    for k, coeff in enumerate(channels(a, b, d)):
        if not 0 < coeff <= 1 / a or not coeff < 1 / b:
            raise ArithmeticError("cross coefficient outside the two-site bound")
        det = 1 / (a * b) - coeff**2
        indices = np.ix_([k, k + 3], [k, k + 3])
        mobility[indices] = [[1 / a, coeff], [coeff, 1 / b]]
        inverse[indices] = [[1 / b / det, -coeff / det], [-coeff / det, 1 / a / det]]
    rotate = np.kron(np.eye(2), frame)
    return rotate @ mobility @ rotate.T / scale, rotate @ inverse @ rotate.T * scale


def error(got, want):
    return float(np.max(np.abs(got - want)) / np.max(np.abs(want)))


def compare(cpu, b, d, frame, swap):
    xyz = np.array([[0.0, 0.0, 0.0], d * frame[:, 0]]) * LENGTH
    radii = np.array([1.0, b]) * LENGTH
    ref, inv = reference(b, d, frame)
    if swap:
        xyz, radii = xyz[::-1], radii[::-1]
        ix = [3, 4, 5, 0, 1, 2]
        ref, inv = ref[np.ix_(ix, ix)], inv[np.ix_(ix, ix)]
    mobility = cpu.mobility(xyz, radii)
    solve = cpu.resistance(xyz, radii, JAC)
    power = VELOCITY @ solve.R @ VELOCITY
    sites = (JAC @ VELOCITY) @ (solve.forces @ VELOCITY)
    expected = inv @ JAC
    errors = {
        "mobility": error(mobility, ref),
        "forces": error(solve.forces, expected),
        "resistance": error(solve.R, JAC.T @ expected),
        "power": error(power, sites),
    }
    positive = min(np.linalg.eigvalsh(x)[0] for x in (mobility, solve.R)) > 0 and power > 0
    ok = bool(positive and all(x <= TOL for x in errors.values()))
    return dict(b=b, d=d, tilted=bool(frame[1, 0]), swap=swap, errors=errors, ok=ok)


def run():
    cases = []
    with DenseRpyMobilityCpu(RpyConfig(eta=ETA)) as cpu:
        for b, distances in ((1.0, (0.25, 1.0, 2.0, 3.0)), (0.5, (0.25, 0.5, 1.0, 1.5, 3.0))):
            for d, frame, swap in product(distances, FRAMES, (False, True)):
                cases.append(compare(cpu, b, d, frame, swap))
        try:
            cpu.mobility(np.zeros((2, 3)), np.full(2, LENGTH))
        except RpyMobilityError as exc:
            refused = "coincident" in str(exc).lower()
        else:
            refused = False
    return {
        "cases": cases,
        "passed": sum(row["ok"] for row in cases),
        "coincident_refused": refused,
        "ok": refused and all(row["ok"] for row in cases),
    }


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    raise SystemExit(int(not result["ok"]))
