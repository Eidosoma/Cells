"""Replay 3:1 exchanger reversals against two published ventricular recordings."""

import json
import math
from decimal import Decimal, localcontext
from functools import cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from cells.kinds import transporter
from tests.unit import test_cycle_kind as fixture

DATA = Path(__file__).parent / "data" / "ncx_current_reversals.json"
# Capacity (fmol/s), sodium and calcium half-saturations (mM), chosen for numerical controls.
PARAMETERS = [(1.0, 20.0, 0.001), (0.25, 100.0, 0.02), (3.0, 8.0, 0.00015)]
ROOT_ATOL_MV = 1e-8


@jax.jit
def clamp(state, control, parameters, voltage_mV):
    volts = jnp.stack((voltage_mV * 1e-3, 0.0))
    result = transporter.probe(state, volts, control, parameters, xp=jnp)
    m, p = result.modes, result.populations
    return (
        m.j[0], m.j_plus[0], m.j_minus[0], p.current_a_to_b_pA,
        p.heat_pJ_s, result.rows.rate[:4], p.valid,
    )


def condition(spec, initial, parameters, control, cases, study, sodium_in):
    c = {
        "Na": (sodium_in, study["external_na_mM"]),
        "Ca": (study["internal_ca_uM"] * 1e-3, study["external_ca_mM"]),
    }
    state, stored = fixture.put(spec, initial, parameters, c)
    state = jax.tree.map(jnp.asarray, state)
    q, ctrl = (jax.tree.map(jnp.asarray, tree) for tree in (parameters, control))
    with localcontext() as ctx:
        ctx.prec = 60
        thermal_V = fixture.SI_R * Decimal(spec.model.temperature_K) / fixture.SI_F
    thermal_mV = 1000 * float(thermal_V)
    sodium_log = math.log(c["Na"][1] / c["Na"][0])
    calcium_log = math.log(c["Ca"][1] / c["Ca"][0])
    expected_root = thermal_mV * (3 * sodium_log - calcium_log)
    four_to_one = thermal_mV * (4 * sodium_log - calcium_log) / 2
    counts = np.asarray([3, -3, -1, 1])[:, None]

    @cache
    def at(mV):
        net, plus, minus, current, heat, rows, valid = map(np.asarray, clamp(state, ctrl, q, mV))
        assert valid.all() and np.isfinite(heat).all() and (heat >= 0).all()
        np.testing.assert_allclose(rows, counts * net, rtol=2e-15, atol=0)
        # One charge inward per forward cycle. Reported membrane current is outward-positive.
        np.testing.assert_allclose(current, -1e-3 * float(fixture.SI_F) * net, rtol=2e-14, atol=0)
        return net, plus, minus, current

    def current(mV, index):
        return float(at(mV)[3][index])

    assert (at(-180.0)[3] < 0).all() and (at(130.0)[3] > 0).all()
    roots = [brentq(current, -180.0, 130.0, args=(i,), xtol=1e-11) for i in range(len(cases))]
    np.testing.assert_allclose(roots, expected_root, rtol=0, atol=ROOT_ATOL_MV)

    # All selected gradients distinguish the two stoichiometries in the numerical control.
    net4, plus4, minus4, _ = at(four_to_one)
    assert (abs(net4) > fixture.JUDGED_TOL * (plus4 + minus4)).all()

    worst = 0.0
    for mV in (expected_root - 20, expected_root, expected_root + 20):
        net, plus, minus, _ = at(mV)
        for i, case in enumerate(cases):
            concentrations, volts = fixture.own(case, stored, mV * 1e-3)
            with localcontext() as ctx:
                ctx.prec = 60
                psi = Decimal(volts) / thermal_V
                f, b, *_ = case.exact(tuple(map(Decimal, concentrations)), psi)
                size = float(f + b)
                expected = [float(f - b), float(f), float(b)]
            error = max(abs(np.array([net[i], plus[i], minus[i]]) - expected)) / size
            assert error <= fixture.JUDGED_TOL
            worst = max(worst, float(error))

    # At fixed concentrations a change of 2 (RT/F) log 2 halves J+ and doubles J−.
    _, f0, b0, _ = at(expected_root)
    _, f1, b1, _ = at(expected_root + 2 * thermal_mV * math.log(2))
    np.testing.assert_allclose(f1 / f0, 0.5, rtol=2e-13)
    np.testing.assert_allclose(b1 / b0, 2.0, rtol=2e-13)
    return {
        "native_reversals_mV": roots, "three_to_one_mV": expected_root,
        "four_to_one_mV": four_to_one, "max_rate_error_over_one_way_sum": worst,
    }


def replay():
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    studies = json.loads(DATA.read_text())
    cases = [fixture.na_ca_case(values, f"exchange_{i}") for i, values in enumerate(PARAMETERS)]
    output = {}
    for dataset, study in studies.items():
        raw = fixture.na_ca_world(*(case.entry for case in cases))
        raw["model"]["temperature_K"] = study["temperature_C"] + 273.15
        with fixture.tk.scoped():
            spec, _, state, p, control = fixture.na_ca_start(raw)
        conditions = {
            na: condition(spec, state, p, control, cases, study, na)
            for na in sorted({row["internal_na_mM"] for row in study["rows"]})
        }
        measurements = []
        for row in study["rows"]:
            prediction = conditions[row["internal_na_mM"]]["native_reversals_mV"][0]
            residual = prediction - row["reversal_mV"]
            comparison = row | {"cells_mV": prediction, "cells_minus_observed_mV": residual}
            if "sem_mV" in row:
                comparison["within_one_reported_sem"] = abs(residual) <= row["sem_mV"]
            measurements.append(comparison)
        output[dataset] = {"conditions": conditions, "measurements": measurements}
    return output


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
