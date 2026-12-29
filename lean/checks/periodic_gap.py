"""Short-lag CPU observations near a cube face and precision-aware restarts.

Neither time integration below reads the engine's quadrature or takes a
higher order engine answer as truth. The two independent time rules share
the same spatial integral. Their spread is a diagnostic, not an error bound.
"""

import argparse
import json
import math
from dataclasses import replace
from functools import cache
from itertools import pairwise

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre

from cells.execution.cuda_fused import periodic_contact as pc

if __package__:
    from .periodic_cube import axis
else:
    from periodic_cube import axis

BOX = (40.0, 40.0, 25.0)
D = 915.0
DT = 1.0 / 80.0
WIDTH = 0.5
DISTANCE = 0.525
DELTA = 7.31e-9  # µM
B = math.sqrt(4 * D * DT)
ORIGIN = (0.0, 0.0, 0.0)
POS = np.array([ORIGIN, (DISTANCE, 0.0, 0.0)])
PAIR = np.ones(2)
# Two halves of the normalized triangular difference density on [-1,1].
Z, W = roots_legendre(16)
Z = np.concatenate(((Z - 1) / 2, (Z + 1) / 2))
W = np.tile(W / 2, 2) * (1 - np.abs(Z))
T, Q = roots_legendre(32)


def spec(width=WIDTH, order=40, background=100.0):
    return pc.PeriodicCubeContactSpec.create(
        box_lengths_um=BOX,
        cube_side_um=width,
        n_bodies=2,
        mode="shared",
        diffusivity_um2_s=D,
        dt_s=DT,
        gl_inner_nodes=order,
        gl_outer_nodes=3 * order // 10,
        background_conc_uM=background,
        k_max=0,
    )


@cache
def spatial(d, length, width, u):
    # Convolve a triangular density with the periodic Gaussian at age u².
    # For small blur use the analytic moments of the truncated normal.
    # For broad blur integrate the smooth Gaussian directly over each half.
    # Even at the last age the nearest omitted image is >14 standard deviations away.
    b = B * u
    if b <= width:
        return axis(d, length, width, b / math.sqrt(2))
    shifts = np.arange(-3, 4)[:, None] * length + d + width * Z
    return float(np.sum(np.exp(-((shifts / b) ** 2)) * W)) / (math.sqrt(math.pi) * b)


@cache
def reference(width, distance, lag):
    def integrand(u):
        overlap = spatial(distance, BOX[0], width, u)
        for length in BOX[1:]:
            overlap *= spatial(0.0, length, width, u)
        return 2 * u * (1 - abs(u * u - lag)) * overlap

    end = math.sqrt(1 + lag)
    # Put breakpoints on both sides of the length and gap time scales.
    pivots = [1.0, width / B, abs(distance - width) / B, distance / B, (width + distance) / B]
    points = sorted({k * p for p in pivots for k in (0.25, 1.0, 4.0) if 0 < k * p < end})
    value, estimate = quad(integrand, 0, end, points=points, limit=200, epsabs=0.0, epsrel=1e-13)
    # Geometric refinement in sqrt(age), splitting only at the triangular
    # time-weight corner. This rule has no location for the image or gap scale.
    edges = sorted([0.0, *(end * 0.6**i for i in range(34)), *([1.0] if lag else [])])
    check = math.fsum(
        (hi - lo)
        / 2
        * math.fsum(w * integrand((lo + hi + (hi - lo) * z) / 2) for z, w in zip(T, Q, strict=True))
        for lo, hi in pairwise(edges)
    )
    assert value > 0 and math.isclose(value, check, rel_tol=8e-14, abs_tol=0.0)
    return value, estimate / value, abs(check - value) / value


def kernels():
    # Test the default at ordinary width, then double both orders for a
    # narrow cube. Include overlap, touch, the narrow gap, and clear separation.
    for width, order in ((WIDTH, 40), (WIDTH, 80), (0.01, 80)):
        s = spec(width, order)
        for ratio in (0.0, 0.5, 0.999, 1.0, 1.0001, 1.001, 1.01, 1.05, 1.10, 1.2, 2.0):
            d = width * ratio
            values = pc.eval_short_lag_kernels(ORIGIN, (d, 0.0, 0.0), s)
            for lag, actual in enumerate(values):
                exact, est, spread = reference(width, d, lag)
                tol = 1e-10 if order == 40 and lag == 0 else 1e-12
                err = abs(actual - exact) / exact
                yield dict(
                    width_um=width,
                    distance_um=d,
                    inner_order=order,
                    lag=lag,
                    reference_um_inv3=exact,
                    observed_um_inv3=actual,
                    relative_error=err,
                    adaptive_estimate=est,
                    two_rule_spread=spread,
                    rtol=tol,
                    passed=err < tol,
                )


def offers():
    # At the second offer, the predictor repeats the first two unit
    # withdrawals. One self and one peer kernel at each of the two ages.
    boundary = math.fsum(reference(WIDTH, d, lag)[0] for d in (0.0, DISTANCE) for lag in (0, 1))
    for order in (40, 80):
        for offset in (-DELTA, DELTA):
            with pc.PeriodicCubeContactCpu(spec(order=order, background=boundary + offset)) as c:
                c.step(POS, PAIR)
                try:
                    seen = c.offer(POS)
                except pc.PeriodicContactError as exc:
                    if "non-positive" not in str(exc):
                        raise
                    seen = None
                yield dict(
                    inner_order=order,
                    boundary_uM=boundary,
                    offset_uM=offset,
                    offers_uM=None if seen is None else seen.tolist(),
                    passed=(
                        seen is None
                        if offset < 0
                        else seen is not None and bool(np.all(np.abs(seen - offset) < 1e-12))
                    ),
                )


def identical(before, after):
    """Compare all exported arrays including signed zeros and compensation."""

    def same(a, b):
        if isinstance(a, np.ndarray):
            return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
        return type(a) is type(b) and a == b

    return before.keys() == after.keys() and all(same(before[k], after[k]) for k in before)


def restarts():
    s = replace(spec(), k_max=1)
    for policy in ("double_double", "auto", "fp64"):
        effective = replace(s, short_lag_precision=policy)
        other = replace(s, short_lag_precision="fp64" if policy == "auto" else "auto")
        with pc.PeriodicCubeContactCpu(s, short_lag_precision=policy) as source:
            source.step(POS, PAIR)
            source.step(POS[::-1].copy(), PAIR / 4)
            packet = source.export_state()
            aligned = (
                packet.get("short_lag_precision") == policy
                and source.spec.sha256 == packet["spec_sha256"] == effective.sha256
            )
            reference = source.step(POS, PAIR / 8)
            end = source.export_state()
        with pc.PeriodicCubeContactCpu(effective) as dst:
            try:
                dst.import_state(packet)
            except ValueError:
                exact = False
            else:
                step = dst.step(POS, PAIR / 8)
                exact = reference.tobytes() == step.tobytes() and identical(end, dst.export_state())
        yield dict(
            policy=policy, test="effective", aligned=aligned, exact=exact, passed=aligned and exact
        )

        malformed = dict(packet, short_lag_precision=other.short_lag_precision)
        legacy = {key: v for key, v in packet.items() if key != "short_lag_precision"}
        # Strict loading must reject a mismatch before writing any state.
        for name, target, record, opt_in, expected in (
            ("strict", other, packet, False, False),
            ("inconsistent", effective, malformed, False, False),
            ("legacy", effective, legacy, False, True),
            ("change", other, packet, True, True),
            ("wrong_geometry", replace(other, cube_side_um=0.6), packet, True, False),
            ("inconsistent_change", other, malformed, True, False),
        ):
            with pc.PeriodicCubeContactCpu(target) as dst:
                before = dst.export_state()
                kwargs = {"allow_precision_change": True} if opt_in else {}
                try:
                    dst.import_state(record, **kwargs)
                except TypeError as exc:
                    if "allow_precision_change" not in str(exc):
                        raise
                    yield dict(policy=policy, test=name, supported=False, passed=False)
                    continue
                except ValueError:
                    accepted = False
                else:
                    accepted = True
                # Across policies the numeric state must be preserved at
                # import. We make no equality claim about later arithmetic.
                preserved = identical(
                    dict(
                        packet,
                        short_lag_precision=target.short_lag_precision,
                        spec_sha256=target.sha256,
                    )
                    if accepted
                    else before,
                    dst.export_state(),
                )
                yield dict(
                    policy=policy,
                    test=name,
                    accepted=accepted,
                    expected=expected,
                    preserved=preserved,
                    passed=accepted == expected and preserved,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    rows = list(restarts()) if args.restart else [*kernels(), *offers()]
    passed = all(row["passed"] for row in rows)
    print(json.dumps(dict(rows=rows, passed=passed), indent=2, allow_nan=False))
    raise SystemExit(0 if passed else 1)
