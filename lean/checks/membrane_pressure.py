"""D554 pressure controls on a closed M2 tetrahedron with zero solute and elastic moduli.

Use the accepted positions to check event work, pressure energy and force.
The reference requires no engine geometry, automatic differentiation or fit.
"""

import json
import math

import jax
import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from validation.membrane.coupled_membrane_benchmarks import build_definition

DT = 2.0**-10
# Two complete pressure pulses, one outward and one inward. Include the final switch.
PRESSURE = (0.0, 0.25, 0.25, 0.0, -0.125, -0.125, 0.0)


def experiment():
    vertices = np.array([[1, 1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]], dtype=float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    species = dict(
        id="A",
        k_on_um_per_s=0.0,
        k_off_per_s=0.0,
        lateral_diffusivity_um2_per_s=0.0,
        initial_bulk_amount_fmol=0.0,
        moieties={"A": 1},
    )
    controls = [
        dict(
            time=i * DT,
            bending_modulus={},
            gaussian_modulus={},
            spontaneous_curvature={},
            pressure_difference=p,
        )
        for i, p in enumerate(PRESSURE)
        if i == 0 or p != PRESSURE[i - 1]
    ]
    return parse_spec(
        build_definition(
            vertices,
            faces,
            species=[species],
            kappa=0.0,
            dt=DT,
            end_time=controls[-1]["time"],
            observation_times=[i * DT for i in range(len(PRESSURE))],
            parameter_controls=controls,
        )
    )


def geometry(x):
    # Signed volume of a tetrahedron and its four vertex derivatives.
    a, b, c = x[1:] - x[0]
    grad = np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)]) / 6
    v = float(a @ grad[0])
    assert v > 0
    return v, np.vstack((-grad.sum(axis=0), grad))


def score():
    spec = experiment()
    result = run(spec)
    obs = result.observations
    np.testing.assert_array_equal(obs.times, np.arange(len(PRESSURE)) * DT)
    np.testing.assert_array_equal(obs.pressure_difference[:, 0], PRESSURE)
    rows, jumps, motion = [], [], []
    previous = 0.0
    for i, p in enumerate(PRESSURE):
        v, grad = geometry(obs.position[i])
        if i:
            motion.append(-previous * (v - rows[-1]["volume_um3"]))
        jumps.append(-(p - previous) * v)
        work = math.fsum(jumps)
        force = abs(p) * np.linalg.norm(grad, axis=1).max()
        eps = 256 * np.finfo(float).eps
        scale = math.fsum(abs(w) for w in jumps)
        np.testing.assert_allclose(obs.volume[i], v, rtol=eps, atol=0)
        np.testing.assert_allclose(obs.max_force[i], force, rtol=eps, atol=0)
        np.testing.assert_allclose(obs.total_free_energy[i], -p * v, rtol=eps, atol=0)
        np.testing.assert_allclose(obs.total_control_work[i], work, rtol=0, atol=eps * scale)
        assert abs(work + math.fsum(motion) + p * v) <= eps * scale
        if jumps[-1]:
            # A second booking at a checkpoint must fail the work comparison.
            assert abs(obs.total_control_work[i] + jumps[-1] - work) > eps * scale
        rows.append(
            dict(
                time_s=i * DT,
                pressure_pJ_per_um3=p,
                volume_um3=v,
                jump_pJ=jumps[-1],
                expected_work_pJ=work,
                observed_work_pJ=float(obs.total_control_work[i]),
                max_force_error_pJ_per_um=float(abs(obs.max_force[i] - force)),
            )
        )
        previous = p
    # The pressure alone returns to zero after each pulse. Check both work signs.
    assert rows[3]["volume_um3"] > rows[1]["volume_um3"]
    assert rows[6]["volume_um3"] < rows[4]["volume_um3"]
    assert work > rows[3]["expected_work_pJ"] > 0
    resumed = run(spec, result.checkpoint_at(3 * DT)).observations
    for field in (
        "times",
        "position",
        "pressure_difference",
        "total_free_energy",
        "total_control_work",
        "max_force",
        "energy_residual",
    ):
        np.testing.assert_array_equal(getattr(resumed, field), getattr(obs, field)[3:])
    return dict(
        rows=rows, restarted_rows=len(resumed.times), nonzero_switches=sum(w != 0 for w in jumps)
    )


if __name__ == "__main__":
    if (
        not __debug__
        or not jax.config.x64_enabled
        or jax.default_backend() != "cpu"
        or jax.config.jax_disable_jit
    ):
        raise RuntimeError("Use JAX CPU float64 with assertions and compilation enabled")
    print(json.dumps(score(), indent=2, allow_nan=False))
