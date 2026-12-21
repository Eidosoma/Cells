"""Part 2 of cells.model.resolved_pump_tissue@3 IMEX Tier-3 suite (sharded from
test_surface_pump_v3_imex.py): RK4 dissipation/work tracking and observed temporal order.
"""

import jax
import numpy as np
import pytest

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from cells.models import surface_pump_v3
from cells.numerics import surface_imex as imex
from tests.unit.test_surface_pump_v3_imex import BACKEND, N2, SOLVERS, selected
from validation.tissue import surface_pump_v3_fixtures as fixtures


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def clear_compiled_programs():
    yield
    jax.clear_caches()


@pytest.fixture(scope="module")
def imex_runs():
    reference = fixtures.definition("clamped", backend=BACKEND)
    reference["execution"].update(dt=2.5e-6, max_steps=1024)
    runs = {("clamped", "rk4"): run(parse_spec(reference))}
    for solver in SOLVERS:
        runs["clamped", solver] = run(
            parse_spec(selected(fixtures.definition("clamped", solver=solver, backend=BACKEND)))
        )
    return runs


@pytest.mark.parametrize(
    "solver, tolerance", [(imex.EULER_ID, 2e-2), (imex.ARS222_ID, 1e-3), (N2, 1e-3)]
)
def test_imex_dissipation_and_work_ledgers_track_rk4(solver, tolerance, imex_runs):
    value, reference = imex_runs["clamped", solver], imex_runs["clamped", "rk4"]
    for key in surface_pump_v3.STATE_TYPE._fields:
        if key.endswith(("_dissipated_energy_pJ", "_work_pJ")):
            expected = np.sum(np.asarray(getattr(reference.final.state, key)))
            actual = np.sum(np.asarray(getattr(value.final.state, key)))
            assert abs(actual - expected) <= tolerance * abs(expected) + 3e-12, key


def test_imex_observed_order_against_rk4_with_channels(imex_runs):
    """Euler first and ARS(2,2,2) second order in Vm, channel flux and energy residual; N2, on
    ARS(2,2,2)'s tableau, second order too."""
    reference = imex_runs["clamped", "rk4"].observations
    for solver, order in ((imex.EULER_ID, 1), (imex.ARS222_ID, 2), (N2, 2)):
        errors, energy = [[], []], []
        for dt in (1e-4, 5e-5, 2.5e-5):
            raw = fixtures.definition("clamped", solver=solver, backend=BACKEND)
            raw["execution"]["dt"] = dt
            value = imex_runs["clamped", solver] if dt == 1e-4 else run(parse_spec(selected(raw)))
            assert value.spec.execution.dt == dt
            for row, key in zip(errors, ("membrane_voltage_V", "channel_flux_fmol_s"), strict=True):
                observed, expected = getattr(value.observations, key), getattr(reference, key)
                row.append(float(np.max(np.abs(observed[-1] - expected[-1]))))
            energy.append(value.diagnostics["max_energy_balance_relative"])
        for values in (*errors, energy):
            rates = np.log2(np.asarray(values[:-1]) / np.asarray(values[1:]))
            assert np.all(rates > order - 0.25), (solver, values)
