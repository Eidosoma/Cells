"""Unforced periodic diffusion. Compare end spectra, independently of offers."""

import argparse
import json
import math
from contextlib import ExitStack
from decimal import Decimal, localcontext
from itertools import product
from pathlib import Path

import numpy as np

# Unequal lengths and cutoffs expose axis permutations and wrong sine indices.
LENGTHS = (2.0, 2.5, 4.0)  # µm
CUTOFF = (3, 2, 1)
D = 0.75  # µm²/s
DT = 1 / 32  # s
STEPS = 8
RTOL = 1e-13  # coefficient-relative, zero must stay exactly zero
PI = Decimal("3.141592653589793238462643383279502884197169399375105820974944592307816406")
SHAPE = tuple(2 * k + 1 for k in CUTOFF)
DC = (..., 0, 0, 0)


def reference():
    """Solve each scalar heat ODE at elapsed time, without using the engine tables."""
    with localcontext() as ctx:
        ctx.prec = 65
        rates = []
        # The two real partners k and -k represent the same spatial pitch.
        for triple in product(*(range(n) for n in SHAPE)):
            wave = [i if i <= k else k - i for i, k in zip(triple, CUTOFF, strict=True)]
            rates.append(
                sum(
                    Decimal(D) * (2 * PI * j / Decimal(length)) ** 2
                    for j, length in zip(wave, LENGTHS, strict=True)
                )
            )
        return [
            np.array([float((-r * Decimal(DT) * n).exp()) for r in rates]).reshape(SHAPE)
            for n in range(1, STEPS + 1)
        ]


def relative_error(actual, expected):
    """No absolute floor. Check zeros separately, including every unexcited mode."""
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ArithmeticError("Nonfinite spectrum or reference")
    nz = expected != 0
    if np.any(actual[~nz] != 0):
        raise ArithmeticError("An initially zero coefficient became nonzero")
    return float(np.max(np.abs((actual[nz] - expected[nz]) / expected[nz]), initial=0))


def variation(a):
    """Squared nonuniform coefficients in each spectrum, never total minus DC."""
    z = a.reshape(-1, math.prod(SHAPE))
    return np.sum(z[:, 1:] ** 2, axis=1)


def start(field, case, mode, shape, pos):
    seed = np.zeros(shape)
    seed[DC] = 0.5
    if case == "slowest":
        seed[..., 0, 0, 1] = 1 / 16
        seed[..., 0, 0, 2] = -3 / 64
    if case in ("mixed", "recent"):
        pattern = np.arange(seed.size).reshape(shape)
        seed[...] = (-1.0) ** pattern * (pattern + 1) / 4096
        seed[DC] = 0.5
    field.import_spectrum(seed)
    if case == "recent":
        # Equal own and supplied totals remove the matched peer contribution.
        amount = 1 / 32
        field.step(
            pos, np.full(2, amount), matched_totals=amount if mode == "focal_matched" else None
        )
        state = field.export_state()
        assert np.any(state["recent"][..., 1, 0, 0] != 0)
        assert np.any(state["delayed"][..., 1, 0, 0] != 0)
    # Start the clock *after* the pulse. Its projection has a separate test.
    return field.export_spectrum()


def x_amplitude(modes, k):
    return np.hypot(modes[..., k, 0, 0], modes[..., k + CUTOFF[0], 0, 0])


def replay(pc, mode, case, factors):
    spec = pc.PeriodicCubeContactSpec.create(
        box_lengths_um=LENGTHS,
        cube_side_um=0.25,
        diffusivity_um2_s=D,
        dt_s=DT,
        background_conc_uM=20.0,
        n_bodies=2,
        mode=mode,
        harmonic_cutoff=CUTOFF,
    )
    pos = np.array([[3, 4, 5], [9, 11, 13]]) / 16
    with ExitStack() as stack:
        field, resumed, collapsed = [
            stack.enter_context(pc.PeriodicCubeContactCpu(spec)) for _ in range(3)
        ]
        initial = start(field, case, mode, spec.spectrum_shape, pos)
        resumed.import_state(field.export_state())
        collapsed.import_spectrum(initial)
        base = variation(initial)
        previous = base
        rows = []
        second = {}
        for n, factor in enumerate(factors, start=1):
            pos = pos + np.array([3, -1, 2]) / 8
            offers = [solver.step(pos, np.zeros(2)) for solver in (field, resumed, collapsed)]
            current = field.export_spectrum()
            # A spectrum-only import forgets the previous pulse for the next
            # short-lag offer. Compare that offer only for a full checkpoint.
            restart = (
                resumed.export_spectrum().tobytes() == current.tobytes()
                and offers[0].tobytes() == offers[1].tobytes()
            )
            reloaded = collapsed.export_spectrum()
            expected = initial * factor
            err = relative_error(current, expected)
            fresh = relative_error(reloaded, expected)
            zero = current[DC].tobytes() == initial[DC].tobytes()
            reload_zero = reloaded[DC].tobytes() == initial[DC].tobytes()
            energy = variation(current)
            bound = base * factor[0, 0, 1] ** 2
            decreasing = (
                np.array_equal(energy, base) if case == "constant" else np.all(energy < previous)
            )
            gap = np.all(energy <= bound * (1 + 3 * RTOL))
            sharp = case != "slowest" or relative_error(energy, bound) <= 3 * RTOL
            # A second harmonic after h has retained exactly as much of
            # its amplitude as the fundamental after 4h in real arithmetic.
            ratio_error = None
            if case == "mixed":
                second[n] = x_amplitude(current, 2) / x_amplitude(initial, 2)
                if n % 4 == 0:
                    ratio_error = relative_error(
                        x_amplitude(current, 1) / x_amplitude(initial, 1), second[n // 4]
                    )
            pair = ratio_error is None or ratio_error <= 3 * RTOL
            ok = (
                pair
                and restart
                and zero
                and reload_zero
                and max(err, fresh) <= RTOL
                and decreasing
                and gap
                and sharp
            )
            rows.append(
                dict(
                    step=n,
                    relative=err,
                    spectrum_restart_relative=fresh,
                    uniform_unchanged=zero,
                    spectrum_restart_uniform_unchanged=reload_zero,
                    full_restart=restart,
                    decreasing=bool(decreasing),
                    gap_bound=bool(gap),
                    slowest_equality=bool(sharp) if case == "slowest" else None,
                    frequency_pair_relative=ratio_error,
                    variation=energy.tolist(),
                    bound=bound.tolist(),
                    ok=bool(ok),
                )
            )
            previous = energy
    return dict(mode=mode, initial=case, spectra=base.size, intervals=rows)


def engine():
    from cells.execution.cuda_fused import periodic_contact as pc

    factors = reference()
    checks = [
        replay(pc, mode, case, factors)
        for mode, case in product(
            ("shared", "focal_self", "focal_matched"), ("constant", "slowest", "mixed", "recent")
        )
    ]
    rows = [row for check in checks for row in check["intervals"]]
    return dict(
        scope="Unforced CPU end spectra. No short-lag reference or device check.",
        lengths_um=LENGTHS,
        cutoff=CUTOFF,
        D_um2_s=D,
        dt_s=DT,
        rtol=RTOL,
        passed=sum(row["ok"] for row in rows),
        total=len(rows),
        max_relative=max(max(row["relative"], row["spectrum_restart_relative"]) for row in rows),
        checks=checks,
    )


def sampled_cosine(x, profiles):
    """Bound interpolation ambiguity, given a range on each marker interval.

    Treat the displayed x grid as exact. Each interval initially ranges
    between its two marker values. An extra common allowance e expands
    both ends of every range, including any overshoot between markers.
    """
    # An interval can straddle the sign change at x = 1/2. Keep its
    # original two concentration bounds on both parts. The integral of
    # the signed weight can nearly vanish while its absolute integral is large.
    split = np.clip(0.5, x[:-1], x[1:])
    primitive = 2 * np.sin(np.pi * x) / np.pi
    middle = 2 * np.sin(np.pi * split) / np.pi
    left, right = middle - primitive[:-1], primitive[1:] - middle
    absolute = np.abs(left) + np.abs(right)
    centers = (profiles[:, :-1] + profiles[:, 1:]) / 2
    radii = np.abs(np.diff(profiles, axis=1)) / 2
    estimate = np.sum(centers * np.diff(primitive), axis=1)
    budget = np.sum(radii * absolute, axis=1)
    # The missing right edge is nonpositive in both projections. The
    # common allowance enters once for each of the two visible profiles.
    missing = 2 * (1 - x[-1])
    margin = estimate[0] - estimate[-1] - budget[0] - budget[-1] - missing
    cost = 2 * np.sum(absolute)
    allowance = 0.02  # Illustration only. A fit residual cannot establish this bound.
    return dict(
        visible_centers=estimate.tolist(),
        visible_radii=budget.tolist(),
        missing_cost=float(missing),
        lower_drop_at_zero_allowance=float(margin),
        cost_per_unit_allowance=float(cost),
        example_allowance=allowance,
        lower_drop_at_example=float(margin - allowance * cost),
        strict_drop_threshold=float(margin / cost),
        scope="Sensitivity only. At every point between two plotted markers, "
        "c/c0 must lie between their values expanded by the allowance on each "
        "side. The grid is fixed. The allowance is unmeasured. A nonpositive "
        "lower bound leaves the sign unresolved.",
    )


def partial_profile(row):
    """Integrate only the visible part. Do not stretch it or normalize each frame."""
    y = np.array(row["profiles"])
    a = row["observed_end_mm"] / row["nominal_width_mm"]
    if not (0.5 <= a < 1 and y.shape == (10, 50) and np.all((0 <= y) & (y <= 1))):
        raise ValueError("Expected ten bounded profiles ending in the second half of the channel")
    x = np.linspace(0, a, y.shape[1])
    mass = np.trapezoid(y, x, axis=1)
    first = np.trapezoid(2 * y * np.cos(np.pi * x), x, axis=1)
    missing = 1 - a
    # On the omitted strip the first cosine is nonpositive. The two
    # profile tails lie in the same interval, so the loss budget is 2m.
    margin = first[0] - first[-1] - 2 * missing
    return dict(
        visible_fraction=a,
        marker_envelope=sampled_cosine(x, y),
        visible_integrals=mass.tolist(),
        visible_first_cosines=first.tolist(),
        mean_bounds=np.column_stack((mass, mass + missing)).tolist(),
        first_cosine_bounds=np.column_stack((first - 2 * missing, first)).tolist(),
        common_mean_interval=[float(max(mass)), float(min(mass + missing))],
        min_first_to_last_drop=float(margin),
        max_equal_error_for_strict_drop=float(margin / 2),
        caveat="Conditional on the displayed partial integrals and 0 <= c/c0 <= 1 in "
        "the omitted strip. The error threshold is a strict upper limit for equal "
        "absolute errors on the two partial projections, not measured uncertainty.",
    )


def observations():
    """Use a single anchor per assay. Do not estimate a common diffusivity."""
    path = Path(__file__).with_name("data") / "periodic_profiles.json"
    data = {r["id"]: r for r in json.loads(path.read_text())["datasets"]}
    geiger = data["geiger2020_dextran_comb@1"]
    davoust = data["davoust1982_albumin_fringes@1"]
    silica = data["van_blaaderen1992_silica_fringes@1"]
    short, long = silica["pitch_um"]
    return {
        "scope": "Within-preparation comparisons. Graph ranges indicate reading "
        "precision. No pooled diffusivity or statistical decision.",
        "geiger": {
            "fundamental_s": geiger["fundamental_half_s"],
            "second_predicted_s": [
                t / geiger["frequency_multiple"] ** 2 for t in geiger["fundamental_half_s"]
            ],
            "second_observed_s": geiger["second_half_s"],
        },
        "davoust": {
            "anchor_pitch_um": davoust["anchor_pitch_um"],
            "anchor_s": davoust["anchor_tau_s"],
            "other_pitches": [
                dict(
                    pitch_squared_um2=x,
                    predicted_s=davoust["anchor_tau_s"] * x / davoust["anchor_pitch_um"] ** 2,
                    observed_s=t,
                )
                for x, t in davoust["other_pitch_squared_um2_tau_s"]
            ],
        },
        "van_blaaderen": {
            "pitches_um": [short, long],
            "short_pitch_s": silica["short_tau_s"],
            "long_predicted_s": [t * (long / short) ** 2 for t in silica["short_tau_s"]],
            "long_observed_s": silica["long_tau_s"],
        },
        "hamada": partial_profile(data["hamada2023_stopped_channel@1"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--observations",
        action="store_true",
        help="report published pattern decays separately from the CPU checks",
    )
    args = parser.parse_args()
    result = observations() if args.observations else engine()
    print(json.dumps(result, indent=2, allow_nan=False))
    if not args.observations and result["passed"] != result["total"]:
        raise SystemExit(1)
