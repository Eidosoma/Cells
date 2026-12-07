"""Compare the two registered symports to their product law and the sign of net sodium entry."""

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from cells.kinds import transporter
from tests.unit import test_cycle_kind as fixture

DATA = Path(__file__).parent / "data" / "haas1982_symport_reversal.json"


@jax.jit
def stage(state, voltage, control, parameters):
    probe = transporter.probe(state, voltage, control, parameters, xp=jnp)
    return (
        probe.modes.j[0], probe.populations.heat_pJ_s,
        probe.populations.charge_a_to_b_fmol_s, probe.populations.valid,
    )


def replay():
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    obs = json.loads(DATA.read_text())
    cases = [fixture.salt_case(salt, 1.0, f"salt_{i}") for i, salt in enumerate(fixture.SALTS)]
    cases.append(fixture.nkcc_case(1.0, "nkcc"))
    raw = fixture.core_world(*(case.entry for case in cases))
    raw["model"]["temperature_K"] = 273.15 + obs["temperature_C"]
    with fixture.tk.scoped():
        spec, _, initial, parameters, control = fixture.na_ca_start(raw)

    # Vary availability and voltage independently while all populations share one stage.
    species = ("Na", "K", "M", "Ca", "S")
    states = {
        "equal": dict.fromkeys(species, (8.0, 8.0)),
        "import": dict.fromkeys(species, (2.0, 8.0)),
        "export": dict.fromkeys(species, (8.0, 2.0)),
        "anion_count": {"Na": (1, 2), "K": (1, 1), "M": (3, 2), "Ca": (1, 1), "S": (1, 1)},
    }
    cell, bath = obs["initial_cell_mM"], obs["bath_mM"]
    for chloride in obs["bath_chloride_mM"]:
        states[chloride] = {
            "Na": (cell["Na"], bath["Na"]), "K": (cell["K"], bath["K"]),
            "M": (cell["Cl"], chloride), "Ca": (1.0, 1.0), "S": (1.0, 1.0),
        }

    worst, checks, lab_rates = 0.0, 0, {}
    q = jax.tree.map(jnp.asarray, parameters)
    experimental_mV = obs["calculated_membrane_voltage_mV"]
    for name, concentrations in states.items():
        state, stored = fixture.put(spec, initial, parameters, concentrations)
        s = jax.tree.map(jnp.asarray, state)
        for availability in (0.0, 0.375, 1.0):
            available = control._replace(
                cycle_availability=control.cycle_availability * availability
            )
            c = jax.tree.map(jnp.asarray, available)
            expected = []
            for case in cases:
                values, volts = fixture.own(case, stored, 0.0)
                forward, backward, *_ = fixture.reference(case.exact, values, volts)
                expected.append(availability * float(forward - backward))
            for voltage_mV in (experimental_mV, 50.0):
                voltage = jnp.asarray([voltage_mV / 1000, 0.0])
                flux, heat, charge, valid = map(np.asarray, stage(s, voltage, c, q))
                assert valid.all() and np.isfinite(heat).all() and (heat >= 0).all()
                np.testing.assert_array_equal(charge, np.zeros(len(cases)))
                # Unit capacity makes availability the sum of the two one-way rates.
                allowance = fixture.JUDGED_TOL * availability
                np.testing.assert_allclose(flux, expected, rtol=0, atol=allowance)
                assert np.all(abs(flux) <= availability + allowance)
                worst = max(worst, float(max(abs(flux - expected))))
                checks += len(cases)
                if name == "anion_count" and availability == 1:
                    # Two anions give products P=8 and N=9. With one anion P=4 and N=3.
                    np.testing.assert_allclose(flux[-1], -1 / 17, rtol=0, atol=allowance)
                    assert abs(flux[-1] - 1 / 7) > allowance
                if isinstance(name, int) and availability == 1 and voltage_mV == experimental_mV:
                    lab_rates[name] = float(flux[-1])

    chloride = np.asarray(obs["bath_chloride_mM"])
    measured = np.asarray(obs["net_sodium_graph_read"])
    np.testing.assert_array_equal(np.sign([lab_rates[c] for c in chloride]), np.sign(measured))
    product_ratio = cell["Na"] * cell["K"] / (bath["Na"] * bath["K"])
    null = cell["Cl"] * math.sqrt(product_ratio)
    lower, upper = max(chloride[measured < 0]), min(chloride[measured > 0])
    assert lower < null < upper
    # Dropping the second anion moves the predicted null below the lower measured endpoint.
    one_anion = cell["Cl"] * product_ratio
    assert one_anion < lower
    return {
        "population_stage_checks": checks, "max_rate_error_fmol_s": worst,
        "nkcc_unit_capacity_rates_fmol_s": lab_rates, "initial_product_null_mM": null,
        "sampled_sign_bracket_mM": [int(lower), int(upper)], "one_anion_null_mM": one_anion,
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
