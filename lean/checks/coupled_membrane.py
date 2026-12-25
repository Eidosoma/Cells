"""Fixed-amount expansion of a closed M2 mesh. Run with CPU JAX in float64.

The reference uses only amounts, temperature and the imposed length ratio.
Subtracting the empty mechanical control isolates the chemical force.
"""

import json
import math

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.specs import parse_spec
from cells.laws.mechanics import coupled_membrane_surface as cms
from cells.laws.mechanics import membrane_surface as ms
from cells.models import coupled_membrane_transport as model
from validation.membrane import coupled_membrane_benchmarks as benchmark
from validation.membrane import helfrich_benchmarks as meshes

TEMP = 310.0
RT = 8.31446261815324e-3 * TEMP  # pJ per fmol
EPS = np.finfo(float).eps


def fixture(stretch):
    vertices, faces = meshes.icosphere(0)
    species = [
        dict(
            id=s,
            k_on_um_per_s=0.4,
            k_off_per_s=0.2,
            lateral_diffusivity_um2_per_s=0.1,
            initial_bulk_amount_fmol=b,
            moieties={s: 1},
        )
        for s, b in (("A", 0.75), ("B", 0.25))
    ]
    raw = benchmark.build_definition(
        vertices * stretch,
        faces,
        species=species,
        temperature_K=TEMP,
        initial_surface_amounts={
            "A": np.arange(len(vertices)) / 64,
            "B": (np.arange(len(vertices)) % 3) / 32,
        },
        kappa=0.05,
        area_modulus=0.1,
        volume_modulus=0.2,
        pressure_difference=0.01,
        extra_vertex_pad=2,
        extra_face_pad=2,
        extra_edge_pad=2,
    )
    return model.initial_values(parse_spec(raw))


def read_energy(x, y, topo, chem, bulk, surf, *, xp):
    g0 = ms.geometry(x, topo.base, xp=xp)
    g1 = ms.geometry(y, topo.base, xp=xp)
    active = topo.base.vertex_active

    def total(g, position):
        ok, _ = cms.coupled_domain_valid_from_geometry(g, position, topo, 1e-4, 1e-3, xp=xp)
        e = cms.chemical_free_energy_pJ(
            bulk,
            surf,
            g.volume,
            g.vertex_area,
            active,
            topo.has_bulk,
            chem.mu0_rt,
            chem.temperature_K,
            xp=xp,
        )
        return ok, e[0]

    ok0, before = total(g0, x)
    ok1, after = total(g1, y)
    delta = cms.chemical_geom_delta_from_geometry(
        g0,
        g1,
        topo,
        xp.sum(bulk),
        xp.sum(surf, axis=0),
        cms.R_PJ_PER_FMOL_K * chem.temperature_K,
        xp=xp,
    )
    return ok0 & ok1, after - before, delta


read_device = jax.jit(read_energy, static_argnames=("xp",))
forces = jax.jit(cms.coupled_forces)


def run(shape, stretch):
    st, layout = fixture(stretch)
    x = np.asarray(st.position)
    topo = model.coupled_topology(layout)
    chem = model.species_parameters(layout)
    mech = model.mechanics(st)
    active = np.asarray(topo.base.vertex_active)
    assert active.sum() == 12 and (~active).sum() == 2
    rt = cms.R_PJ_PER_FMOL_K * float(chem.temperature_K)
    records = []
    for scale in (0.5, 1.0, 1.125, 2.0):
        # Translate too. A net force would make the moment depend on this offset.
        y = np.where(active[:, None], scale * x + [0.25, -0.5, 0.75], x)
        empty = np.zeros_like(active, dtype=float)
        mechanical = np.asarray(forces(y, topo, mech, 0.0, empty, rt))
        for case in ("empty", "bulk", "surface", "mixed"):
            bulk = layout.initial_bulk_amount * (case in ("bulk", "mixed"))
            surf = layout.initial_surface_amount * (case in ("surface", "mixed"))
            nb, ns = math.fsum(bulk), math.fsum(surf.flat)
            target = RT * (3 * nb + 2 * ns)
            dg = -target * math.log(scale)
            tol = 512 * EPS * RT * (nb + ns)
            errors = []
            for engine, xp in ((read_energy, np), (read_device, jnp)):
                ok, full, geometric = engine(x, y, topo, chem, bulk, surf, xp=xp)
                assert ok
                errors.extend([abs(float(full) - dg), abs(float(geometric) - dg)])
            f = np.asarray(forces(y, topo, mech, nb, surf.sum(axis=0), rt)) - mechanical
            assert np.all(f[~active] == 0)
            net = np.linalg.norm(f.sum(axis=0))
            moment = math.fsum((f * y).flat)
            assert all(e <= tol for e in errors), (shape, case, scale, errors, tol)
            assert abs(moment - target) <= tol and net * scale <= tol, (
                shape,
                case,
                scale,
                net,
                moment,
                target,
            )
            # A bulk-only pressure term would omit the surface contribution.
            if ns:
                assert abs(moment - 3 * RT * nb) > tol
            records.append(
                dict(
                    shape=shape,
                    case=case,
                    scale=scale,
                    bulk_fmol=nb,
                    surface_fmol=ns,
                    delta_pJ=dg,
                    max_energy_error_pJ=max(errors),
                    force_moment_pJ=moment,
                    moment_error_pJ=abs(moment - target),
                    net_force_pJ_per_um=float(net),
                    limit_pJ=tol,
                )
            )
    return records


if __name__ == "__main__":
    if (
        not __debug__
        or not jax.config.x64_enabled
        or jax.default_backend() != "cpu"
        or jax.config.jax_disable_jit
    ):
        raise RuntimeError("Use JAX CPU float64 with assertions and compilation enabled")
    rows = run("regular", [1, 1, 1]) + run("stretched", [1.08, 0.96, 1.04])
    print(json.dumps(dict(passed=len(rows), results=rows), indent=2, allow_nan=False))
