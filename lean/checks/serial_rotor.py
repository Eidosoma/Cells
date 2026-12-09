"""FR-78. Replay the registered two-step rotor and read the fixed-drive load series."""

import json
import math
from decimal import Decimal, localcontext
from itertools import combinations, pairwise, product
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from cells.laws.cycles import ion_rotary_serial
from cells.laws.mechanics import overdamped_rotor as rotor

DATA = Path(__file__).with_name("data") / "lo2013_rotor_loads.json"
ELEMENTARY_CHARGE_C = 1.602176634e-19


def reference(log_k, x, external_work, drag, energy, measured_work):
    """Unshifted two-transition weights, an analytic slope and an independent rate bracket."""
    k = log_k.exp()
    u = ((-x - energy) / 2).exp()
    base = u + 1 / u + 1

    def rates(w):
        r = (w - energy).exp()
        den = base + r
        plus, minus = k * u / den, k * r / (u * den)
        return plus, minus, k * r * (u + base / u) / den**2

    def net(w):
        if w == -x:
            return Decimal(0)
        plus, minus, _ = rates(w)
        return plus - minus

    free = net(external_work)
    lo, hi = sorted((Decimal(0), free))
    if drag == 0:
        lo = hi = free
    for _ in range(180):
        mid = (lo + hi) / 2
        if mid - net(external_work + drag * mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2, rates(measured_work)


def engine_controls():
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    form = ion_rotary_serial.CYCLE.serial_loaded
    assert form.drive_split == 0.5
    drive = 4.0
    drags = (0.0, 0.125, 2.0, 12.0)
    grid = list(product((-3.0, 0.0, 3.0), (-2.0, 0.0, drive - 2**-28, drive, 8.0), drags))
    energies, external, drags_array = jnp.asarray(grid, dtype=jnp.float64).T
    log_k, x = 0.625, -drive
    roots = jax.jit(rotor.solve_serial_scalar)(
        log_k, x, external, drags_array, energies, form.drive_split
    )
    assert np.all(rotor.root_admitted(roots))
    plus, minus, net, share, _, neg_slope = jax.jit(rotor.serial_one_way)(
        log_k, x, roots.w, energies, form.drive_split
    )
    assert np.all((0 < share) & (share < 1))
    np.testing.assert_array_equal(np.sign(roots.j), np.sign(drive - external))
    np.testing.assert_array_equal(np.sign(net), np.sign(drive - roots.w))
    np.testing.assert_allclose(plus / minus, jnp.exp(-(x + roots.w)), rtol=8e-15, atol=0)

    rate_errors, slope_errors, scaled_rate_errors = [], [], []
    with localcontext() as ctx:
        ctx.prec = 70
        for i, (energy, w0, drag) in enumerate(grid):
            values = map(Decimal.from_float, (log_k, x, w0, drag, energy, float(roots.w[i])))
            root, (ref_plus, ref_minus, ref_slope) = reference(*values)
            turnover = ref_plus + ref_minus
            rate_error = abs(Decimal.from_float(float(roots.j[i])) - root)
            scaled_rate_errors.append(float(rate_error / turnover))
            rate_errors.append(float(rate_error))
            slope_errors.append(abs(float(neg_slope[i]) - float(ref_slope)) / float(ref_slope))
            np.testing.assert_allclose(
                [plus[i], minus[i]], [float(ref_plus), float(ref_minus)], rtol=8e-15, atol=0
            )
    assert max(scaled_rate_errors) <= 32 * np.finfo(float).eps
    assert max(slope_errors) <= 32 * np.finfo(float).eps
    # Each positive-rate quartet varies only viscous drag. Reversing the predicted order fails.
    drag_steps = np.diff(np.asarray(roots.j).reshape(-1, len(drags)), axis=1)
    forward = np.asarray(external)[::len(drags)] < drive
    assert np.all(drag_steps[forward] < 0) and np.all(drag_steps[~forward] >= 0)
    return {
        "admitted_scalar_cases": len(grid),
        "forward_drag_series": int(np.sum(forward)),
        "max_abs_rate_error_cycles_per_s": max(rate_errors),
        "max_rate_error_over_one_way_sum": max(scaled_rate_errors),
        "max_relative_slope_error": max(slope_errors),
    }


def load_observations():
    data = json.loads(DATA.read_text())
    points = data["points"]  # Prescribed load order, heaviest first.
    # One monovalent ion through a potential difference in mV, expressed in pN nm.
    ion_energy = abs(data["sodium_motive_force_mV"]) * 1e-3 * ELEMENTARY_CHARGE_C * 1e21
    speeds = [p["speed_Hz"] for p in points]
    torques = [p["torque_pN_nm"] for p in points]
    order = [np.sign(a - b) for a, b in combinations(torques, 2)]
    limits = [2 * math.pi * t / ion_energy for t in torques]
    # Each central boundary is bracketed by two integer step counts. The active rate sign
    # is parameter-independent. The unit capacity and zero intermediate energy set no speed fit.
    counts = np.array([[math.floor(n), math.ceil(n)] for n in limits])
    assert np.all(counts > 0)
    thermal_energy = rotor.kbt_pn_nm(data["temperature_C"] + 273.15)
    drive = ion_energy / thermal_energy
    works = 2 * np.pi * np.asarray(torques)[:, None] / (counts * thermal_energy)
    split = ion_rotary_serial.CYCLE.serial_loaded.drive_split
    _, _, rates, _, _, _ = jax.jit(rotor.serial_one_way)(0.0, -drive, works, 0.0, split)
    assert np.all(rates[:, 0] < 0) and np.all(rates[:, 1] > 0)
    return {
        "dataset_id": data["dataset_id"],
        "speed_Hz_heaviest_to_lightest": speeds,
        "torque_pN_nm_heaviest_to_lightest": torques,
        "speed_increases_as_drag_falls": all(b > a for a, b in pairwise(speeds)),
        "torque_pairs_in_predicted_order": int(order.count(1)),
        "torque_pairs_tied": int(order.count(0)),
        "torque_pairs_in_reverse_order": int(order.count(-1)),
        "nominal_available_energy_per_ion_pN_nm": ion_energy,
        "central_lower_limits_ions_per_turn": limits,
        "compiled_reverse_forward_step_counts_at_central_torques": counts.tolist(),
    }


if __name__ == "__main__":
    print(json.dumps({"engine": engine_controls(), "experiment": load_observations()},
                     indent=2, allow_nan=False))
