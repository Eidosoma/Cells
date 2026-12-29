"""Check inward neutral flux and the relaxation of a closed tissue pair."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import jax
import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from cells.laws.electrochemistry import ghk_leak
from cells.laws.routes import passive_permeation
from tests.unit import test_passive_routes_kind as fixture
from validation.passive import passive_reference as reference
from validation.tissue.secreted_species_fixtures import SPECIES


def components():
    # The first pair has more material outside and a higher concentration inside.
    c_in = np.array([2.0, 1.0, 2.0, 1.0, 2.0])
    c_out = np.array([1.0, 2.0, 2.0, 2.0, 1.0])
    opening = np.array([1.0, 1.0, 1.0, 0.0, 0.5])
    voltage = np.array([-0.1, 0.1, 0.0, 0.05, 0.1])
    v_in, v_out = 0.5, 2.0  # pL
    area, perm = fixture.AREA, fixture.P
    expected = [
        reference.closed_pair(0.0, a * v_in, b * v_out, v_in, v_out, area * perm * m)
        for a, b, m in zip(c_in, c_out, opening, strict=True)
    ]
    # The independent reference counts positive transfer from inside to outside.
    inward = -np.array([p["flux_fmol_per_s"] for p in expected])
    rates = np.array([p["k"] for p in expected])
    flux = np.asarray(jax.jit(passive_permeation.flux_fmol_s)(c_in, c_out, area, perm, opening))
    neutral_ghk = jax.jit(ghk_leak)(c_in, c_out, voltage, 0, 300.0, area, perm, opening)
    assert flux.dtype == np.float64
    np.testing.assert_allclose(flux, inward, atol=0, rtol=1e-14)
    np.testing.assert_allclose(neutral_ghk, inward, atol=0, rtol=1e-14)
    np.testing.assert_allclose(
        -flux / v_out - flux / v_in, -rates * (c_out - c_in), atol=0, rtol=1e-14
    )
    amount_gradient = c_out[0] * v_out - c_in[0] * v_in
    assert amount_gradient > 0 and flux[0] < 0
    return {
        "cases": len(flux),
        "max_flux_error_fmol_s": float(np.max(np.abs(flux - inward))),
        "unequal_volume_inward_flux_fmol_s": float(flux[0]),
    }


def tissue():
    raw = fixture.closed_pair()
    spec = parse_spec(raw)
    species = spec.model.species_ids.index(SPECIES)
    cell = spec.model.cells[0]
    outside_index = next(i for i, node in enumerate(spec.model.extracellular) if node.id == "ecs_0")
    outside = spec.model.extracellular[outside_index]
    a, b = cell.initial_amount_fmol[species], outside.initial_amount_fmol[species]
    expected = reference.closed_pair(
        spec.experiment.end_time, a, b, cell.volume_pL, outside.volume_pL, fixture.P * fixture.AREA
    )
    state = run(spec).final.state
    measured = np.array(
        [
            a + state.amount_increment[species, 0],
            b + state.extracellular_amount_increment[species, outside_index],
        ]
    )
    analytic = np.array([expected["n_a"], expected["n_b"]])
    np.testing.assert_allclose(measured, analytic, rtol=5e-4, atol=0)
    moved = float(state.passive_transferred[species, 0])
    assert moved < 0 and expected["delta_a"] < 0
    changes = [
        state.amount_increment[species, 0],
        state.extracellular_amount_increment[species, outside_index],
    ]
    np.testing.assert_allclose(changes, [moved, -moved], rtol=1e-14, atol=0)
    return {
        "model": raw["model"]["id"],
        "end_s": spec.experiment.end_time,
        "rate_per_s": expected["k"],
        "inward_transfer_fmol": moved,
        "reference_transfer_fmol": expected["delta_a"],
        "max_final_amount_error_fmol": float(np.max(np.abs(measured - analytic))),
        "max_final_amount_relative_error": float(np.max(np.abs((measured - analytic) / analytic))),
    }


def fraction_window(changes, epsilon):
    bounds = [((a - epsilon) / (d + a), (a + epsilon) / (d + a)) for d, a in changes]
    return max(lo for lo, _ in bounds), min(hi for _, hi in bounds)


def volume_diagnostics(droplets, insert):
    """Treat the rounded readings as inputs to conditional volume tests only."""
    initial = droplets["start_mM"]["donor"]
    cap = droplets["illustrative_upper_mM"]
    donor, receiver = (droplets["nominal_nL"][s] for s in ("donor", "receiver"))
    # If neither compartment exceeds cap at the indicated donor time, the
    # following balance bound holds even without exact coincidence of readings.
    missing = initial * donor - (donor + receiver) * cap
    assert missing > 0
    profile = insert["approximate_profile"]
    changes = [
        (
            insert["start_mM"]["donor"] - row["donor_mM"],
            row["receiver_mM"] - insert["start_mM"]["receiver"],
        )
        for row in profile
    ]
    assert all(d > 0 and a > 0 for d, a in changes)
    # Test the finite-record theorem by direct interval intersection. Retain
    # the attaining pair and verify that every smaller allowance is excluded
    # by its cross-product, even when the volumes are left unspecified.
    bounds = [
        (abs(d * b - e * a) / (d + a + e + b), i, j)
        for i, (d, a) in enumerate(changes)
        for j, (e, b) in enumerate(changes)
        if i < j
    ]
    epsilon, i, j = max(bounds)
    lower, upper = fraction_window(changes, epsilon)
    assert 0 < lower == upper < 1
    assert all(abs(lower * (d + a) - a) <= epsilon for d, a in changes)
    tighter = fraction_window(changes, epsilon * Fraction(99, 100))
    assert tighter[0] > tighter[1]
    # A synthetic exact record has zero minimum. Changing only the last
    # receiver reading breaks exact closure while keeping the signs.
    exact = [(Fraction(k), Fraction(2 * k)) for k in range(1, 5)]
    assert fraction_window(exact, 0) == (Fraction(2, 3),) * 2
    lo, hi = fraction_window(exact[:-1] + [(Fraction(4), Fraction(7))], 0)
    assert lo > hi
    return {
        "droplets_fixed_volumes": {
            "common_ceiling_mM": float(cap),
            "minimum_missing_pmol": str(missing),
            "equilibrium_mM": float(initial * donor / (donor + receiver)),
        },
        "insert_common_fraction": {
            "limiting_hours": [int(profile[k]["time_h"]) for k in (i, j)],
            "minimum_allowance_mM": str(epsilon),
            "attaining_donor_fraction": str(lower),
            "tighter_interval_empty": True,
        },
        "scope": "Hypothetical fixed volumes and representative synchronous changes. "
        "The allowance is a consistency threshold, not measured precision.",
    }


def caffeine():
    """Score the gradient sign. No measured permeability or common transfer time is used."""
    path = Path(__file__).with_name("data") / "caffeine_transfer.json"
    data = json.loads(path.read_text(), parse_float=Fraction, parse_int=Fraction)
    studies = [data["nisisako2012_caffeine_droplets@1"], data["frison2026_caffeine_insert@1"]]
    droplets, insert = studies
    # Receiver inside. The fixture supplies only a positive prefactor. Probe
    # both orientations and the equal-concentration null in the same batch.
    donor = np.array([float(s["start_mM"]["donor"]) for s in studies])
    receiver = np.array([float(s["start_mM"]["receiver"]) for s in studies])
    inside = np.concatenate((receiver, donor, donor))
    outside = np.concatenate((donor, receiver, donor))
    flux = np.asarray(
        jax.jit(passive_permeation.flux_fmol_s)(inside, outside, fixture.AREA, fixture.P, 1.0)
    )
    assert flux.dtype == np.float64 and np.isfinite(flux).all()
    signs = np.sign(flux).reshape(3, len(studies))
    assert np.array_equal(signs[1], -signs[0]) and (signs[2] == 0).all()
    end = insert["approximate_profile"][-1]
    later = [
        (droplets["plotted_donor"]["approx_mM"], min(droplets["plotted_receiver"]["approx_mM"])),
        (end["donor_mM"], end["receiver_mM"]),
    ]
    rows = []
    for k, (d, a) in enumerate(later):
        rows.append(
            dict(
                study=studies[k]["citation"],
                signs_inward_reversed_equal=signs[:, k].astype(int).tolist(),
                passed=bool(signs[0, k] > 0 and 0 < d < donor[k] and a > receiver[k]),
            )
        )
    return dict(
        law=passive_permeation.LAW_ID,
        rows=rows,
        passed=all(r["passed"] for r in rows),
        sensitivity=volume_diagnostics(droplets, insert),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--caffeine", action="store_true", help="compare paired transfer directions"
    )
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    with jax.default_device(jax.devices("cpu")[0]):
        if args.caffeine:
            result = caffeine()
            print(json.dumps(result, indent=2, allow_nan=False))
            raise SystemExit(0 if result["passed"] else 1)
        print(
            json.dumps({"components": components(), "tissue": tissue()}, indent=2, allow_nan=False)
        )
