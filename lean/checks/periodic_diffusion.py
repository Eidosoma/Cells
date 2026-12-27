"""Unforced periodic diffusion. Compare end spectra, independently of offers."""

import argparse
import json
import math
from contextlib import ExitStack
from decimal import Decimal, localcontext
from itertools import product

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
            err = relative_error(current, initial * factor)
            fresh = relative_error(collapsed.export_spectrum(), initial * factor)
            zero = current[DC].tobytes() == initial[DC].tobytes()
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


def observations():
    # Approximate figure coordinates, except for the printed anchors noted
    # below. Endpoints of read-off ranges are not statistical confidence limits.
    geiger = (3.6, 3.8)
    davoust = [(220, 9), (680, 25), (1670, 64)]
    return {
        "scope": "Within each preparation, scale one observed time by the squared pitch ratio. "
        "No pooled diffusivity, significance test or common rate.",
        "geiger": {
            "source": "10.1016/j.bpj.2020.07.013 Fig. 3C, blue data, half amplitude",
            "fundamental_s": geiger,
            "second_predicted_s": [t / 4 for t in geiger],
            "second_observed_s": (0.9, 1.0),
        },
        "davoust": {
            "source": "10.1002/j.1460-2075.1982.tb00018.x pp. 1236–37, Figs. 5–6, e-fold time",
            "printed_pitch_um": 51,
            "printed_s": 98.7,
            "other_pitches": [
                dict(pitch_squared_um2=x, predicted_s=98.7 * x / 51**2, observed_s=t)
                for x, t in davoust
            ],
        },
        "van_blaaderen": {
            "source": "10.1063/1.462795 pp. 4597–98, Fig. 4, colloid e-fold time",
            "printed_pitches_um": [21.7, 36.6],
            "short_pitch_s": [18, 19],
            "long_predicted_s": [t * (36.6 / 21.7) ** 2 for t in (18, 19)],
            "long_observed_s": 51,
        },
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
