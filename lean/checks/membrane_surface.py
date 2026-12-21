"""FR-69 half-steps and D526 closed meshes. Run from lean/ with CPU JAX x64."""

import argparse
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.specs import parse_spec
from cells.laws.electrochemistry import R
from cells.laws.mechanics import membrane_surface as ms
from cells.models import pump_composite
from cells.operators import volume_surface_exchange as vse
from validation.membrane import fr69_volume_surface_benchmarks as fr
from validation.membrane import helfrich_benchmarks as hb


def fixture(amounts, lateral_only):
    # Bulk 2 µm³, areas 1 and 3 µm². A common rate scale of 1/2 on the second patch.
    rate = 0.0 if lateral_only else 0.5
    sp = dict(
        id="S",
        catalogue=None,
        evidence=None,
        k_on_um_per_s=rate,
        k_off_per_s=rate,
        lateral_diffusivity_um2_per_s=0.5,
    )
    raw = fr.build_vse_definition(
        cells=[("cell_0", 2.0)],
        species_defs=[sp],
        bulk_amounts_fmol={"S": {"cell_0": amounts[0]}},
        patches=[
            dict(
                id=name,
                area_um2=area,
                binding_scale=scale,
                bulk_node=dict(kind="cell", id="cell_0"),
                initial_amounts_fmol=dict(S=n),
            )
            for name, area, scale, n in (("a", 1.0, 1.0, amounts[1]), ("b", 3.0, 0.5, amounts[2]))
        ],
        edges=[dict(id="edge", patch_a="a", patch_b="b", conductance=1.0)],
        dt=1.0,
        end_time=1.0,
    )
    spec = parse_spec(raw)
    model = pump_composite.model_for(spec.model)
    model.check_definition(spec)
    return model, spec, *model.initial_values(spec)


def exact(initial, h, lateral_only):
    """Apply the degree-three stability polynomial in rational amount coordinates."""

    def derivative(x):
        b, a, z = x
        f = (a - z / 3) / 2
        u = v = Q(0)
        if not lateral_only:
            u = b / 4 - a / 2
            v = 3 * b / 8 - z / 4
        return (-u - v, u - f, v + f)

    term = tuple(map(Q, initial))
    result = list(term)
    for k in range(1, 4):
        term = tuple(Q(h) * v / k for v in derivative(term))
        result = [x + y for x, y in zip(result, term, strict=True)]

    # G/RT uses the bulk volume in pL and the amount on each patch at unit bulk activity.
    def energy(x):
        scale = 1 if lateral_only else 1000
        return sum(
            n * ((n / c).ln() - 1)
            for n, c in zip(
                x, (Decimal("0.002"), Decimal(1) / scale, Decimal(3) / scale), strict=True
            )
            if n
        )

    with localcontext() as ctx:
        ctx.prec = 60
        end = [Decimal(v.numerator) / v.denominator for v in result]
        heat = Decimal(str(R)) * Decimal("0.310") * (energy(map(Decimal, initial)) - energy(end))
    return np.array(result, dtype=float), float(heat)


compiled_step = jax.jit(partial(vse.apply_half_step, xp=jnp))


def half_steps(start, state, h, p):
    for backend, step in (("numpy", partial(vse.apply_half_step, xp=np)), ("jax", compiled_step)):
        result, valid = step(state, h, p)
        result = jax.tree.map(np.asarray, result)
        actual = np.array(
            [
                start[0] + result.amount_increment[p.vse_species_rows[0], 0],
                *(start[1:] + result.vse_surface_increment_fmol[0]),
            ]
        )
        preserved = all(
            np.asarray(u).tobytes() == v.tobytes() for u, v in zip(state, result, strict=True)
        )
        yield backend, bool(valid), actual, float(result.vse_dissipated_energy_pJ[0]), preserved


def exchange():
    rows = []
    for case, start, lateral_only in (
        ("empty", (12, 0, 0), False),
        ("reverse", (1, 8, 3), False),
        ("equilibrium", (4, 2, 6), False),
        ("lateral", (1, 4, 0), True),
        ("uniform", (1, 2, 6), True),
    ):
        _, _, state, p = fixture(start, lateral_only)
        limit = 1.0 if lateral_only else 0.5
        for h in (0.0, limit / 2, limit, math.nextafter(limit, math.inf)):
            want = h <= limit
            ref, heat = exact(start, h if want else 0.0, lateral_only)
            for backend, valid, actual, booked, preserved in half_steps(start, state, h, p):
                err = float(np.max(np.abs(actual - ref)))
                mass = abs(math.fsum(actual) - sum(start))
                idle = not want or h == 0 or case in ("uniform", "equilibrium")
                ok = (
                    want == valid
                    and err < 1e-13
                    and mass < 1e-13
                    and np.all(actual >= np.array(start) / 2)
                    and actual[0] > 0
                    and booked >= 0
                    and abs(heat - booked) < 1e-12
                    and preserved == idle
                )
                rows.append(
                    dict(
                        case=case,
                        h=h,
                        backend=backend,
                        accepted=valid,
                        unchanged=preserved,
                        reference_fmol=ref.tolist(),
                        amount_error_fmol=err,
                        mass_error_fmol=mass,
                        heat_pJ=booked,
                        heat_error_pJ=abs(heat - booked),
                        passed=bool(ok),
                    )
                )
    return rows


def limits():
    """Score finite power, the D532 empty-receiver convention and step heat separately.

    A positive incoming flux with an empty receiver has infinite limiting
    power. The finite interval still has a finite free-energy difference.
    """
    op = vse.VolumeSurfaceExchange()
    rows = []
    h = 0.25
    for route in ("binding", "lateral"):
        lateral_only = route == "lateral"
        for x in (24.0, 480.0):
            for y in (0.0, 6e-306, 6e-308):
                # First patch for binding, first edge for lateral transport.
                start = (1.0, x, 3 * y) if lateral_only else (2 * x, y, 1.0)
                model, spec, state, p = fixture(start, lateral_only)
                ref, heat = exact(start, h, lateral_only)
                flux = (x - y) / 2
                assert np.all(ref > 0) and heat > 0 and math.isfinite(heat)
                power = flux * R * 0.310 * (math.log(x) - math.log(y)) if y else None
                with np.errstate(over="ignore", invalid="ignore"):
                    obs = op.observe(state, state, None, p, None, model, spec)
                    raw = vse.compute_half_step(state, h, p, xp=np)
                    trials = list(half_steps(start, state, h, p))
                col = (
                    "vse_lateral_flux_fmol_per_s"
                    if lateral_only
                    else "vse_binding_flux_fmol_per_um2_s"
                )
                observed = float(obs[col][0, 0])  # first patch has area 1
                rate = float(obs[f"vse_{route}_dissipation_rate_pJ_per_s"][0, 0])
                rate_ok = math.isclose(rate, power, rel_tol=1e-12) if y else None
                empty_ok = rate == math.inf if not y else None
                steps = {}
                for backend, valid, actual, booked, preserved in trials:
                    ok = (
                        valid
                        and np.allclose(actual, ref, rtol=1e-12, atol=0)
                        and math.isclose(booked, heat, rel_tol=1e-12)
                    )
                    steps[backend] = dict(
                        accepted=valid, unchanged=preserved, heat_pJ=booked, passed=bool(ok)
                    )
                rows.append(
                    dict(
                        route=route,
                        initial_fmol=start,
                        h=h,
                        flux_fmol_s=observed,
                        reference_power_pJ_s=power,
                        observed_power_pJ_s=rate if math.isfinite(rate) else str(rate),
                        power_passed=rate_ok,
                        empty_receiver_passed=empty_ok,
                        numpy_trial_dn_fmol=raw.dn_surf[0].tolist(),
                        numpy_trial_heat_finite=bool(np.isfinite(raw.heat_pJ[0])),
                        reference_fmol=ref.tolist(),
                        reference_heat_pJ=heat,
                        steps=steps,
                        passed=observed == flux
                        and (rate_ok if y else empty_ok)
                        and all(t["passed"] for t in steps.values()),
                    )
                )
    return rows


def geometry():
    def measures(x, t, xp):
        g = ms.geometry(x, t, xp=xp)
        unit = xp.ones_like(g.vertex_area)
        zero = xp.zeros(1)
        m = ms.Mechanics(unit, unit, 0 * unit, zero, zero + 1, zero, zero + 1, zero)
        bend, gaussian, _, _ = ms.energy_terms_from_geometry(g, t, m, xp=xp)
        return (
            xp.sum(g.vertex_area),
            g.total_area,
            g.volume,
            xp.sum(bend),
            xp.sum(gaussian),
            xp.min(g.vertex_area),
            xp.sum(g.face_in_blend),
        )

    compiled = jax.jit(partial(measures, xp=jnp))
    rows = []
    for name, (x, face), chi in (
        ("sphere", hb.icosphere(1), 2),
        ("torus", hb.torus_mesh(), 0),
        ("blend", fr.prolate_icosphere(subdivisions=1, radius_xy=1.0, stretch_z=2.0), 2),
        ("stretched", fr.prolate_icosphere(subdivisions=1, radius_xy=1.0, stretch_z=2.5), 2),
    ):
        t = fr.closed_mesh_topology(len(x), face)
        assert int(t.euler_characteristic) == chi
        # Independent Heron areas and signed tetrahedra about the origin.
        tri = x[face]
        a, b, c = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).T
        s = (a + b + c) / 2
        area = math.fsum(np.sqrt(s * (s - a) * (s - b) * (s - c)))
        volume = math.fsum(np.linalg.det(tri)) / 6
        assert volume > 0
        for backend, evaluate in (("numpy", partial(measures, xp=np)), ("jax", compiled)):
            for scale, shift in ((1.0, 0.0), (1.0, 7.0), (2.0, 7.0)):
                vertex, total, vol, bending, deficit, least, band = map(
                    float, evaluate(x * scale + shift * np.array([1.0, -2.0, 3.0]), t)
                )
                if shift == 0:
                    base = bending
                area_err = max(abs(vertex - total), abs(total - scale**2 * area))
                vol_err = abs(vol - scale**3 * volume)
                gb = abs(deficit - 2 * math.pi * chi)
                dh = abs(bending - base)
                ok = (
                    least > 0
                    and area_err < 1e-11
                    and vol_err < 1e-11
                    and gb < 1e-11
                    and bending > 0
                    and dh < 1e-11
                )
                rows.append(
                    dict(
                        mesh=name,
                        backend=backend,
                        scale=scale,
                        shift=shift,
                        blended_faces=int(band),
                        area_error=area_err,
                        volume_error=vol_err,
                        deficit_error=gb,
                        bend=bending,
                        bend_error=dh,
                        passed=ok,
                    )
                )
    assert all(row["blended_faces"] for row in rows if row["mesh"] == "blend")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=("exchange", "geometry", "limits"))
    section = parser.parse_args().section
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    rows = {"exchange": exchange, "geometry": geometry, "limits": limits}[section]()
    passed = all(row["passed"] for row in rows)
    print(json.dumps(dict(section=section, rows=rows, passed=passed), allow_nan=False, indent=2))
    raise SystemExit(int(not passed))
