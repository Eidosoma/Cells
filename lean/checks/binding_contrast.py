"""Which score differences survive in the mixed Y,Z binding response?

Read the two Hessians and the differentiated residual at fixed log inputs.
Compare with independent rational intervals before and after rounding the
reference. A separate control feeds centered scores to the engine's form
and moment helpers. This isolates one off-diagonal entry, with no Newton
step, parser, or change to the engine's response.
"""

import json
import math
from fractions import Fraction as Q

import binding_response as br
import jax
import jax.numpy as jnp
import numpy as np
from binding_resolution import nearest
from binding_trial import exp_interval

from cells.laws.reactions import rapid_binding as kernel

COUNTS = (7, 9, 11)
ORIGINAL = (-41.10934415174217, -36.84594798216156, -30.647473966933717)
NEIGHBORS = tuple((-41.0, -62.0, -50.0 - i * 2.0**-47) for i in (1, 2))
TOL = Q(1, 2**45)
ENTRIES = ((1, 2), (2, 1))


def magnitude(scores):
    """The exact magnitude is 99 exp(Y+Z)/partition^2, in mM."""
    weights = [exp_interval(s - max(scores)) for s in scores]
    lo, hi = zip(*weights, strict=True)
    left = 99 * lo[2] * lo[3] / sum(hi) ** 2
    right = 99 * hi[2] * hi[3] / sum(lo) ** 2
    assert 0 < left <= right
    return left, right


def allowance(value, interval):
    """Evaluate both versions of the entry comparison on a stored Y,Z value."""
    lo, hi = interval
    ref = nearest(lo, hi)
    assert max(abs(ref - lo), abs(ref - hi)) <= lo / 2**52
    observed = -Q(float(value))
    assert observed > 0
    # The benchmark subtracts two like-signed nearby floats. Check its actual
    # rounding, including the scale, against the same dyadic expression.
    rounded = abs(observed - ref) / (TOL * ref)
    assert (abs(value + float(ref)) <= br.TERM_TOLERANCE * float(ref)) == (rounded <= 1)
    low = max(lo - observed, observed - hi, Q(0)) / (TOL * hi)
    high = max(abs(observed - lo), abs(observed - hi)) / (TOL * lo)
    if low <= 1 < high:
        raise ArithmeticError("unresolved physical entry error")
    return dict(
        value_mM=float(value),
        rounded_target_ratio=float(rounded),
        registered=rounded <= 1,
        real_target_ratio=[
            math.nextafter(float(low), -math.inf),
            math.nextafter(float(high), math.inf),
        ],
        within_real_bound=high <= 1,
    )


def centered(scores, counts, *, xp):
    """Feed already centered scores at zero log activities. Retain physical counts."""
    _, _, p = kernel._forms(
        xp.zeros((3, 1)), scores, counts, xp.ones_like(scores, dtype=bool), xp=xp
    )
    cov = kernel._moments(p, counts, xp=xp)[2]
    return cov[0, 1, 2, 0], cov[0, 2, 1, 0]


compiled = jax.jit(lambda a, n: centered(a, n, xp=jnp))


def control(scores, interval):
    counts = np.vstack((np.zeros(3), -np.diag(COUNTS)))[None]
    shifted = np.array([[float(s - max(scores)) for s in scores]])
    pairs = {"numpy": centered(shifted, counts, xp=np), "jax_jit_cpu": compiled(shifted, counts)}
    return dict(
        scores=shifted[0].tolist(),
        entries={
            name: [allowance(float(x), interval) for x in pair] for name, pair in pairs.items()
        },
    )


def case(logs, rows):
    scores = (Q(0),) + tuple(-n * Q(x) for x, n in zip(logs, COUNTS, strict=True))
    stored = tuple(Q(float(s)) for s in scores)
    interval = magnitude(scores)
    ref = nearest(*interval)
    _, values, scale = br.common_reference(logs, COUNTS, 1.0)
    for i, j in ENTRIES:
        assert -Q(float(values[i, j])) == Q(float(scale[i, j])) == ref
    entries = {}
    for row in rows:
        assert row["log_free_over_1mM"] == logs and row["binder_mM"] == 1.0
        entries[row["backend"]] = [allowance(row["matrix_mM"][i][j], interval) for i, j in ENTRIES]
    assert set(entries) == {"numpy", "jax_jit_cpu", "residual_jacobian"}
    return dict(
        logs=logs,
        rounding_errors=[str(t - s) for s, t in zip(scores, stored, strict=True)],
        stored_scores=list(map(float, stored)),
        reference_mM=-float(ref),
        products_only_reference_mM=-float(nearest(*magnitude(stored))),
        engine=entries,
        subtract_after_rounding=control(stored, interval),
        subtract_before_rounding=control(scores, interval),
    )


def report():
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    assert Q(float(br.TERM_TOLERANCE)) == TOL
    assert math.nextafter(NEIGHBORS[0][2], -math.inf) == NEIGHBORS[1][2]
    logs = (ORIGINAL, *NEIGHBORS)
    rows = list(br.curvature_rows(COUNTS, [(x, 1.0) for x in logs]))
    assert len(rows) == 9
    cases = [case(x, [r for r in rows if r["log_free_over_1mM"] == x]) for x in logs]
    a, b = cases[1:]
    assert a["stored_scores"] == b["stored_scores"]
    assert a["stored_scores"][-1] == 550 + 2.0**-43
    assert a["subtract_after_rounding"]["scores"] == b["subtract_after_rounding"]["scores"]
    assert a["subtract_before_rounding"]["scores"] != b["subtract_before_rounding"]["scores"]
    first, second = -Q(a["reference_mM"]), -Q(b["reference_mM"])
    gap = (1 - TOL) * second - (1 + TOL) * first
    assert gap > 0

    def passed(entries):
        return all(entry["registered"] for e in entries.values() for entry in e)

    return dict(
        scope="fixed Y,Z entries in both orders, 1 mM binder",
        cases=cases,
        disjoint_gap_mM=float(gap),
        term_tolerance=float(TOL),
        centered_control_passed=all(
            passed(c["subtract_before_rounding"]["entries"]) for c in cases
        ),
        passed=all(passed(c["engine"]) for c in cases),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("the reference requires Python assertions")
    result = report()
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
