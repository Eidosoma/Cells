"""FR-72. Reconstruct a turned rotor's three booked energies from observed speeds."""

import json
import math

import jax
import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from tests.unit import test_cycle_kind as fixture


def replay():
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    dt, count, drag_per_hz, torque = 2.5e-4, 20, 0.01, -0.15
    # The FR-72 stall-crossing fixture holds the applied torque for the entire
    # transient. Each observed speed therefore uses the control of its step.
    raw = fixture.rotor_world(
        [fixture.rotary("m0", ion="X", capacity_fmol_s=1e-2)],
        [fixture.shaft("r0", "m0", (drag_per_hz, "Hz"), count)],
        [fixture.torque("r0", (0.0, torque))],
        end=8 * dt,
        x=(26.0, 10.0),
    )
    raw["execution"].update(dt=dt, max_steps=16)
    raw["experiment"]["observation_times"] = [k * dt for k in range(9)]
    raw = fixture._leak(raw)
    raw["model"]["channels"][-1]["max_permeability_m_per_s"] = 5e-8
    with fixture.scoped():
        result = run(parse_spec(fixture.trapezoid_booked(raw)))
    rows = result.observations
    omega = np.asarray(rows.rotor_speed_rad_s)[:, 0]
    assert omega.shape == (9,) and np.all(np.isfinite(omega))
    assert min(omega) < 0 < max(omega)
    gamma = drag_per_hz / (2 * math.pi)
    scale = count * 1e-9  # pN nm to pJ for all rotors
    powers = {
        "drag": scale * gamma * omega**2,
        "external": scale * torque * omega,
        "population": scale * (gamma * omega - torque) * omega,
    }
    books = {
        "drag": rows.rotor_dissipated_energy_pJ,
        "external": rows.rotor_external_work_pJ,
        "population": rows.rotor_population_energy_pJ,
    }
    ledger_limit = 1e-20  # pJ, the compiled FR-72 transient's rotor-energy criterion
    assert float(result.diagnostics["max_rotor_energy_error_pJ"]) <= ledger_limit
    worst = {}
    for name, power in powers.items():
        cumulative = np.asarray(books[name])[:, 0]
        booked = np.diff(cumulative)
        expected = dt * (power[:-1] + power[1:]) / 2
        # Absolute terms retain their scale at reversal and in the subtraction
        # of two cumulative rows. Population work also uses the solved cycle
        # flux. Differencing its ledger admits one residual at each endpoint.
        scale_pj = abs(cumulative[:-1]) + abs(cumulative[1:]) + dt * (abs(power[:-1]) + abs(power[1:]))
        allowance = 64 * np.finfo(float).eps * scale_pj
        if name == "population":
            allowance += 2 * ledger_limit
        error = abs(booked - expected)
        assert np.all(error <= allowance), (name, error, allowance)
        worst[name] = float(max(error))
    delta_heat = np.diff(np.asarray(books["drag"])[:, 0])
    assert np.all(delta_heat >= 0)
    # Averaging speed before squaring discards heat when the endpoints differ.
    wrong_heat = dt * scale * gamma * ((omega[:-1] + omega[1:]) / 2) ** 2
    wrong_error = float(max(abs(delta_heat - wrong_heat)))
    assert wrong_error > max(ledger_limit, worst["drag"])
    return {
        "steps": len(delta_heat),
        "speed_range_rad_s": [float(min(omega)), float(max(omega))],
        "min_drag_increment_pJ": float(min(delta_heat)),
        "max_abs_increment_error_pJ": worst,
        "averaged_speed_plant_error_pJ": wrong_error,
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
