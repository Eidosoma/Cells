"""Hook B on CPU. Compare against unreduced drag, force balances and a rigid-motion exponential."""

import json
import math
from dataclasses import replace
from itertools import product

import numpy as np
from scipy.linalg import expm

from cells.execution.cuda_fused import hooks

KBT = 4.1e-9  # pJ
ANGLE = 2 * math.pi / 26
DT = 0.002
SHAPE = np.array([0.025, -0.015])
EYE = np.eye(3)
# Two free body coordinates followed by five relative shaft coordinates.
A = np.array([[2.0, 0.25], [0.25, 1.5]])
B = np.array([[-0.032, -0.06, -0.05, -0.04, -0.05], [0.008, 0.005, 0.01, 0.007, 0.006]])
D = 0.004 + np.diag([0.076, 0.08, 0.09, 0.072, 0.083])
GRAND = np.block([[A, B], [B.T, D]])


def fixture(mode, tau):
    assert np.linalg.eigvalsh(GRAND).min() > 0
    velocity = -np.linalg.solve(A, B)
    signs = np.array([[1 - 2 * ((mask >> i) & 1) for i in range(5)] for mask in range(32)])
    gears = ANGLE * signs
    # Solve in the flux basis. The body map acts on signed relative angular velocities.
    R = (D + B.T @ velocity)[None, :, :] * gears[:, :, None] * gears[:, None, :]
    azimuth = 2 * math.pi * np.arange(5) / 5
    spec = hooks.StokesPivotSpec.create(
        resistance_matrix=R,
        body_velocity_map=np.tile(velocity, (32, 1, 1)),
        pivot_link=0.012 * signs,
        pivot_ratio=np.linspace(0.3, 0.7, 32),
        shaft_axes=np.column_stack([np.cos(azimuth), np.sin(azimuth)]),
        pivot_drag=[1.25, 0.75],
        viscoelastic_tau_s=tau,
        viscoelastic_stiffness=2.0,
        use_exact_helical_integral=True,
        coupling_mode=mode,
        body_roll_ratio=np.linspace(0.85, 1.15, 32),
    )
    assert not spec.verify()
    return spec


def reference(point, spec, mask, active):
    # Recover axial shaft work directly from the unreduced force vector.
    gear = ANGLE * (1.0 - 2.0 * active)
    v = np.r_[point.speed, point.spin, point.rel_omega]
    force = GRAND @ v
    axial = force[2:] * gear
    assert np.max(abs(point.abs_omega - (point.spin + gear * point.j))) < 1e-12
    assert abs(point.roll_rate - spec.body_roll_ratio[mask] * point.spin) < 1e-12
    c = spec.shaft_axes * spec.pivot_link[mask, :, None] * spec.pivot_ratio[mask]
    a, h = point.rate_perp, point.shape_rate
    d, stiffness = spec.pivot_drag
    k = spec.viscoelastic_stiffness
    tau = spec.viscoelastic_tau_s
    if spec.coupling_mode == "direct":
        k = k * stiffness if tau else 0.0
        torque = c.T @ point.j
        assert np.max(abs(torque - d * a)) < 1e-12
        if tau:
            assert np.max(abs(torque - k * (SHAPE + tau * h))) < 1e-12
        load = axial + c @ (a + h)
        fluid = v @ force + d * (a @ a)
        hinge = k * tau * (h @ h)
        storage = k * (SHAPE @ h)
    else:
        w = active / max(1, sum(active))
        slip = c * point.j[:, None] - a
        assert np.max(abs(w @ slip - a + h / 2)) < 1e-12
        mid = SHAPE + DT * h / 2
        if tau:
            assert np.max(abs(h - a / 2 + k * mid)) < 1e-12
        load = axial + d * w * np.sum(c * slip, axis=1)
        fluid = v @ force + d * (a @ a - a @ h + h @ h + w @ np.sum(slip**2, axis=1))
        hinge = 0.0
        storage = d * k * (mid @ h)
    if not tau:
        assert not h.any()
    return force[:2], load, KBT * np.array([fluid, hinge, storage])


def solve_checks():
    worst = np.zeros(4)
    count = 0
    for mode, tau in product(("direct", "mask_averaged"), (0.0, 0.05)):
        spec = fixture(mode, tau)
        for mask, drive in product(range(32), (-2.0, 6.0)):
            active = np.array([(mask >> i) & 1 for i in range(5)])
            pt = hooks.solve_stokes_pivot(
                spec,
                active,
                mask.bit_count(),
                drv=drive,
                shape=SHAPE,
                dt=DT,
                kb_pJ=KBT,
                angle=ANGLE,
                attempt_s=100.0,
                h_free_mM=1e-4,
                intermediate=4.0,
                pause_factor=1000.0,
            )
            force, load, (fluid, hinge, storage) = reference(pt, spec, mask, active)
            # Substitute into the original rate equation independently of Newton’s residual.
            u = math.exp((drive - 4) / 2)
            flux = -100.0 / 1.1 * u * np.expm1(load - drive) / (1 + u + 1 / u + np.exp(load - 4))
            power = KBT * (pt.j @ load)
            dissipated = KBT * pt.j * (drive - load)
            assert np.all(dissipated >= 0) and fluid >= 0 and hinge >= 0
            p_error = max(
                abs(pt.fluid_viscous_pJ_s - fluid),
                abs(pt.hinge_heat_pJ_s - hinge),
                abs(pt.motor_heat_pJ_s - sum(dissipated)),
                abs(power - pt.delivered_work_pJ_s),
                abs(power - fluid - hinge - storage),
            )
            _, _, _, new_shape, stored, heat = hooks.stokes_pivot_travel(
                np.zeros(3),
                EYE[0],
                EYE[1],
                SHAPE,
                pt,
                DT,
                spec,
            )
            assert heat >= 0
            if mode == "direct":
                k = spec.viscoelastic_stiffness * spec.pivot_drag[1] if tau else 0.0
                expected = k * KBT * (pt.shape_target @ (new_shape - SHAPE))
            else:
                k = spec.viscoelastic_stiffness * spec.pivot_drag[0] if tau else 0.0
                expected = DT * storage
            energy = 0.5 * k * KBT * (new_shape @ new_shape - SHAPE @ SHAPE)
            worst = np.maximum(
                worst,
                [
                    max(abs(force)),
                    max(abs(pt.j - flux)),
                    p_error,
                    max(abs(stored - energy), abs(heat + stored - expected)),
                ],
            )
            count += 1
    assert np.all(worst < [1e-12, 1e-10, 1e-18, 1e-23]), worst
    return dict(
        cases=count,
        force_torque_max=worst[0],
        flux_max_s=worst[1],
        power_max_pJ_s=worst[2],
        step_max_pJ=worst[3],
    )


def pose_checks():
    spec = fixture("direct", 0.0)
    pt = hooks.solve_stokes_pivot(spec, np.zeros(5), 0, drv=6.0)
    axis = np.array([2.0, -3.0, 6.0]) / 7
    worst = np.zeros(2)
    count = 0
    for exact, direction, angle in product(
        (False, True),
        (*EYE, axis, -axis),
        (0.0, 1e-9, 1e-5, 0.01, math.pi / 2, math.pi, 2 * math.pi, 11.0),
    ):
        phi = direction * angle
        src = replace(pt, speed=1.0, roll_rate=phi[0], rate_perp=phi[1:])
        pos, head, tan, *_ = hooks.stokes_pivot_travel(
            np.zeros(3),
            EYE[0],
            EYE[1],
            SHAPE,
            src,
            1.0,
            replace(spec, use_exact_helical_integral=exact),
        )
        # exp of the homogeneous rigid-body generator gives a unit-length travel reference.
        gen = np.zeros((4, 4))
        gen[:3, :3] = np.cross(phi, EYE).T
        gen[:3, 3] = EYE[0]
        target = expm(gen)
        goal = target[:3, 3] if exact else expm(gen / 2)[:3, 0]
        frame = np.column_stack([head, tan, np.cross(head, tan)])
        assert abs(np.linalg.det(frame) - 1) < 2e-14
        worst = np.maximum(worst, [np.max(abs(frame - target[:3, :3])), np.max(abs(pos - goal))])
        count += 1
    assert np.all(worst < [2e-13, 1e-11]), worst
    # Isolate the transverse component at the boundary of the small-angle series.
    # Report its scale separately from the absolute error of the whole translation.
    rows = []
    for angle in (math.nextafter(1e-6, 0.0), 1e-6, 1e-5, 1e-4):
        src = replace(pt, speed=1.0, roll_rate=0.0, rate_perp=np.array([0.0, angle]))
        pos, *_ = hooks.stokes_pivot_travel(np.zeros(3), EYE[0], EYE[1], SHAPE, src, 1.0, spec)
        y = 2 * math.sin(angle / 2) ** 2 / angle
        assert abs(pos[1] - y) < 1e-10
        rows.append(dict(angle=angle, measured_um=pos[1], expected_um=y, relative=(pos[1] - y) / y))
    return dict(cases=count, frame_max=worst[0], position_max_um=worst[1], small_turn=rows)


if __name__ == "__main__":
    print(
        json.dumps(
            {"mechanics": solve_checks(), "travel": pose_checks()}, indent=2, allow_nan=False
        )
    )
