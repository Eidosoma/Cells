"""Check the public force-free body solve against an exactly constructed block matrix."""

import json

import numpy as np

from cells.definitions.specs import ConfigError
from cells.execution.live_session import GrandResistanceCoupling


def check(g, exponents):
    # R = [A, A C; C^T A, S + C^T A C] has Schur complement S by construction.
    a = np.diag([2.0, 3.0, 1.0, 4.0, 3.0, 2.0])
    a[0, 3] = a[3, 0] = 0.25
    c = np.array(
        [[0.25, -0.5], [-0.125, 0.25], [0.0, 0.25], [0.125, 0.25], [-0.5, 0.0], [0.25, 0.5]]
    )[:, :g]
    s = np.array([[4.0, -0.5], [-0.5, 2.0]])[:g, :g]
    scale = np.power(10.0, exponents[: 6 + g])
    matrix = np.block([[a, a @ c], [c.T @ a, s + c.T @ a @ c]]) * np.outer(scale, scale)
    names = tuple(f"shaft{i}" for i in range(g))
    coupling = GrandResistanceCoupling(names, matrix)
    body = np.vstack(coupling.propulsion_mobility())
    actual = coupling.effective_shaft_resistance_pN_nm_s_per_rad() * 1e-21
    target = s * np.outer(scale[6:], scale[6:])
    np.testing.assert_allclose(actual / np.outer(scale[6:], scale[6:]), s, rtol=2e-13, atol=3e-15)
    assert np.all(np.linalg.eigvalsh(actual / np.outer(scale[6:], scale[6:])) > 0)
    np.testing.assert_allclose(body * scale[:6, None] / scale[None, 6:], -c, rtol=2e-13, atol=2e-15)
    rows = []
    directions = np.eye(g).tolist() + [[-1.0] if g == 1 else [1.0, -2.0]]
    for d in directions:
        shaft = np.array(d) / scale[6:]
        speed = np.concatenate([body @ shaft, shaft])
        wrench = matrix @ speed
        residual = float(np.max(np.abs(wrench[:6] / scale[:6])))
        full = float(speed @ wrench)
        reduced = float(shaft @ actual @ shaft)
        expected = float(shaft @ target @ shaft)
        assert residual < 3e-14 and reduced > 0
        np.testing.assert_allclose([reduced, full], expected, rtol=2e-13)
        rows.append(
            dict(
                power_scaled=full,
                relative_power_error=abs(full - reduced) / expected,
                scaled_force_residual=residual,
            )
        )
    indefinite = matrix.copy()
    indefinite[0, -1] = indefinite[-1, 0] = 2 * np.sqrt(matrix[0, 0] * matrix[-1, -1])
    try:
        GrandResistanceCoupling(names, indefinite)
    except ConfigError:
        pass
    else:
        raise AssertionError("Indefinite resistance with positive diagonal was accepted")
    return dict(shafts=g, diagonal_scaling=exponents[: 6 + g], directions=rows)


if __name__ == "__main__":
    print(
        json.dumps(
            [
                check(g, scales)
                for g in (1, 2)
                for scales in ([0] * 8, [-4, -4, -4, -11, -11, -11, -11, -11])
            ],
            indent=2,
        )
    )
