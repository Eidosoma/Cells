"""Check ATP cargo transport against its held-fuel law and a red-beet pump stall estimate."""

import json
import math
from functools import cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from cells.kinds import transporter
from tests.unit import test_cycle_kind as fixture

DATA = Path(__file__).parent / "data" / "briskin1995_pump_stall.json"
ROOT_ATOL_MV = 1e-8


@jax.jit
def clamp(state, control, parameters, voltage_mV):
    volts = jnp.stack((voltage_mV / 1000, 0.0))
    probe = transporter.probe(state, volts, control, parameters, xp=jnp)
    mode, pop = probe.modes, probe.populations
    return (mode.j[0], mode.j_plus[0], mode.j_minus[0], pop.current_a_to_b_pA,
            pop.heat_pJ_s, pop.valid)


def voltage_clamp(state, control, parameters):
    @cache
    def at(mv):
        stage = clamp(state, control, parameters, mv)
        net, plus, minus, current, heat, valid = map(np.asarray, stage)
        assert valid.all() and np.isfinite(heat).all() and (heat >= 0).all()
        return net, plus, minus, current

    return at


def current_root(at, index, low, high):
    return brentq(lambda mv: at(mv)[3][index], low, high, xtol=1e-11)


def numerical_controls():
    concentrations = {"Na": (3, 4), "Ca": (1.25, 2), "M": (4, 2), "S": (2, 5), "Y": (3, 4),
                      "ATP": (1, 1), "ADP": (20, 20), "Pi": (50, 50)}
    cases = [
        fixture.pump_case(role, n, (0.5 * n, 2, 0.5), f"pump_{role}_{n}",
                          n_end="b" if n == 2 else "a")
        for role in ("Na", "Ca", "M", "S", "Y") for n in range(1, 5)
    ]
    with fixture.tk.scoped():
        spec, _, initial, parameters, control = fixture.core_start(cases)
    q, c = (jax.tree.map(jnp.asarray, tree) for tree in (parameters, control))
    thermal = 1000 * fixture.CORE_RT_F
    standard = fixture.FUEL_MU["ADP"] + fixture.FUEL_MU["Pi"] - fixture.FUEL_MU["ATP"]
    roots = {}
    root_errors, shift_errors, rate_errors = [], [], []
    neutral_checks = 0
    for multiplier in (1, 2):
        recipe = concentrations | {"ADP": (20 * multiplier, 20 * multiplier)}
        state, stored = fixture.put(spec, initial, parameters, recipe)
        at = voltage_clamp(jax.tree.map(jnp.asarray, state), c, q)

        for i, case in enumerate(cases):
            name = case.entry["id"]
            count = case.entry["parameters"]["stoichiometry"]
            concentrations_np, orientation = fixture.own(case, stored, 1.0)
            inside, outside, atp, adp, pi = concentrations_np
            fuel = standard + math.log(adp * pi / atp)
            # Compare net and both one-way rates with the independent rational 60-digit reference.
            for mv in (-100.0, 0.0, 100.0):
                net, plus, minus, current = at(mv)
                f, b, *_ = fixture.reference(case.exact, concentrations_np, orientation * mv / 1000)
                error = max(abs(net[i] - float(f - b)), abs(plus[i] - float(f)),
                            abs(minus[i] - float(b))) / float(f + b)
                rate_errors.append(error)
                assert error <= fixture.JUDGED_TOL
                charge = orientation * case.q * net[i]
                np.testing.assert_allclose(current[i], 0.001 * float(fixture.SI_F) * charge,
                                           rtol=2e-14, atol=0)

            if case.q == 0:
                # A neutral cargo carries material at all three clamps with exactly zero current.
                assert at(0.0)[0][i] != 0
                assert at(-100.0)[0][i] == at(0.0)[0][i] == at(100.0)[0][i]
                # Set the chemical stall separately for each n, in the population's orientation.
                neutral = (1.0, math.exp(-fuel / count))
                if orientation < 0:
                    neutral = neutral[::-1]
                balanced, _ = fixture.put(spec, initial, parameters, recipe | {"Y": neutral})
                balanced = jax.tree.map(jnp.asarray, balanced)
                for mv in (-100.0, 100.0):
                    j, fwd, back, _, _, ok = clamp(balanced, c, q, mv)
                    assert bool(ok[i])
                    assert abs(float(j[i])) <= fixture.JUDGED_TOL * float(fwd[i] + back[i])
                neutral_checks += 1
                continue

            # Find the current zero without using its theoretical location as a bracket.
            root = current_root(at, i, -140.0, 140.0)
            expected = orientation * thermal * (fuel + count * math.log(outside / inside)) / case.q
            root_errors.append(abs(root - expected))
            for offset in (-5.0, 5.0):
                assert np.sign(at(root + offset)[0][i]) == np.sign(orientation * case.q * offset)
            if multiplier == 2:
                expected_shift = orientation * thermal * math.log(2) / case.q
                shift_errors.append(abs(root - roots[name] - expected_shift))
            roots[name] = root
        at.cache_clear()
    assert max(root_errors) < ROOT_ATOL_MV and max(shift_errors) < ROOT_ATOL_MV
    return {"charged_roots": len(root_errors), "fuel_shifts": len(shift_errors),
            "neutral_checks": neutral_checks, "rate_comparisons": len(rate_errors),
            "max_root_error_mV": max(root_errors), "max_shift_error_mV": max(shift_errors),
            "max_rate_error_over_one_way_sum": max(rate_errors)}


def beet_stall():
    study = json.loads(DATA.read_text())
    thermal_V = study["printed_mV_per_pH"] / (1000 * math.log(10))
    temperature_K = thermal_V * float(fixture.SI_F / fixture.SI_R)
    energy_J_mol = study["estimated_hydrolysis_kcal_per_mol"] * 4184
    fuel = energy_J_mol / (float(fixture.SI_R) * temperature_K)
    cis, trans = (1000 * 10 ** -study[k] for k in ("cis_pH", "trans_pH"))
    count = study["h_per_atp"]
    # Unit fuel activities put the published total hydrolysis drive into the standard term once.
    rows = {"ATP": (0, -fuel, 1, 1), "ADP": (0, 0, 1, 1), "Pi": (0, 0, 1, 1),
            "H": (1, 0, cis, trans)}
    entry = fixture.pump_case("Na", count, (1.0, cis, 1.0)).entry
    entry["roles"]["role"] = "H"
    raw = fixture.core_world(entry, rows=rows)
    raw["model"]["temperature_K"] = temperature_K
    with fixture.tk.scoped():
        _, _, state, parameters, control = fixture.na_ca_start(raw)
    s, c, q = (jax.tree.map(jnp.asarray, tree) for tree in (state, control, parameters))

    root = current_root(voltage_clamp(s, c, q), 0, -185.0, 0.0)
    predicted = 1000 * energy_J_mol / (float(fixture.SI_F) * count) + (
        study["printed_mV_per_pH"] * (study["cis_pH"] - study["trans_pH"])
    )
    assert abs(root - predicted) < ROOT_ATOL_MV
    return {"compiled_stall_mV": root, "formula_mV": predicted,
            "suppression_mV_text": study["suppression_mV_text"],
            "cells_minus_text_mV": root - study["suppression_mV_text"],
            "cells_minus_abstract_mV": root - study["reversal_mV_abstract"]}


if __name__ == "__main__":
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    results = {"controls": numerical_controls(), "beet": beet_stall()}
    print(json.dumps(results, indent=2, allow_nan=False))
