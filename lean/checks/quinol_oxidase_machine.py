"""D561 quinol oxidase. Compare three stall helpers with chemical rows and native flux.

Run on CPU with JAX x64. Model presets specify counts only. The synthetic
potentials below put equilibrium in a convenient range for numerical controls.
"""

import json
import math
from decimal import Decimal as D
from decimal import localcontext
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.specs import ConfigError, parse_spec
from cells.definitions.surface_pump_v3_spec import control_values
from cells.kinds import transporter
from cells.machines import quinol_oxidase as oxidase
from cells.models import surface_pump_v3 as tissue
from cells.registry import machines, species_registry
from cells.registry.models import get_model

MACHINE = machines.active().lookup("cells.machine.quinol_oxidase@1")
GEARS = {
    "ecoli_cytochrome_bo3": 8,
    "ecoli_cytochrome_bd1": 4,
    "mtb_cytochrome_bd": 4,
    "tbrucei_alternative_oxidase": 0,
}
TEMP = 310.0
QH2, Q, O2 = 1.4, 0.6, 0.2  # free mM
CAP = 5e-4  # fmol/s
K_O2 = 2e-5  # M, even when c0 is 1 mM


def reference(h, mu, c0, hn, hp, v, q=Q, oxygen=O2):
    """Sum the five dimensionless row potentials in decimal arithmetic."""
    with localcontext() as ctx:
        ctx.prec = 60
        thermal = D("1.380649e-23") * D(TEMP) / D("1.602176634e-19")
        rows = [(-2, "QH2", QH2), (-1, "O2", oxygen), (2, "Q", q), (-h, "H", hn), (h, "H", hp)]
        chemical = sum(nu * (D(mu[key]) + (D(c) / D(c0)).ln()) for nu, key, c in rows)
        x = chemical - h * D(v) / thermal
        # For each independent control, ask what change would cancel this residual.
        ratio = D(q) / D(QH2) * (-x / 2).exp()
        voltage = D(v) + thermal * x / h if h else None
        ph = ((D(hp) / D(hn)).ln() - x / h) / D(10).ln() if h else None
        return (float(x), float(ratio), float(voltage) if h else None, float(ph) if h else None)


def standard(c0):
    return species_registry.potential_set_values(
        "cells.potential_set.beard2005@1", temperature_K=TEMP, standard_concentration_mM=c0
    )


def analytic(h, c0, ph_n, ph_p, v):
    hn, hp = (1000 * 10**-ph for ph in (ph_n, ph_p))
    _, r, voltage, ph = reference(h, standard(c0), c0, hn, hp, v)
    load = dict(n_H=h, o2_mM=O2, standard_concentration_mM=c0, temperature_K=TEMP)
    ratio = oxidase.thermodynamic_stall_quinone_ratio(**load, vm_V=v, ph_n=ph_n, ph_p=ph_p)
    assert abs(ratio / r - 1) < 2e-13
    solutes = dict(**load, qh2_mM=QH2, q_mM=Q)
    if not h:
        for helper in (
            oxidase.thermodynamic_stall_potential_V,
            oxidase.thermodynamic_stall_delta_ph,
        ):
            try:
                helper(**solutes)
            except ConfigError as exc:
                assert "electroneutral" in str(exc)
            else:
                raise AssertionError("Electroneutral flux cannot select a unique clamp")
        return (ratio, None, None)
    root = oxidase.thermodynamic_stall_potential_V(**solutes, h_n_mM=hn, h_p_mM=hp)
    dph = oxidase.thermodynamic_stall_delta_ph(**solutes, vm_V=v)
    assert abs(root - voltage) < 1e-13 and abs(dph - ph) < 1e-12
    return (ratio, root, dph)


def probe(structure, state, control, p, vm, *, xp):
    read, ok = tissue._stage_read(state, p, tissue._kinds(structure), xp=xp)
    obs = transporter.probe(read, xp.stack((vm, 0.0)), control, p, xp=xp)
    modes = obs.modes
    return (
        ok & obs.populations.valid[0],
        modes.x[0, 0],
        modes.j[0, 0],
        modes.j_plus[0, 0],
        modes.j_minus[0, 0],
        obs.rows.rate[:5, 0],
        obs.populations.charge_a_to_b_fmol_s[0],
        obs.populations.heat_pJ_s[0],
    )


compiled = jax.jit(partial(probe, xp=jnp), static_argnums=0)


def world(prep, c0, buffer, q_factor, o_factor, *, shift=False):
    h = GEARS[prep]
    hn, hp = 1000 * 10**-7.4, 1000 * 10**-7.0
    # Avoid assigning ubiquinol thermodynamics to the menaquinol preparation.
    # Use a mild synthetic load for AOX as well, to resolve both gross rates.
    synthetic = prep in ("mtb_cytochrome_bd", "tbrucei_alternative_oxidase")
    mu = standard(c0)
    if synthetic:
        mu = {
            key: u + math.log(c0 / 1000) for key, u in dict(QH2=1.0, O2=8.0, Q=2.0, H=0.0).items()
        }
    _, ratio, voltage, _ = reference(h, mu, c0, hn, hp, -0.15)
    v = voltage if h else -0.15
    q, oxygen = (Q if h else ratio * QH2) * q_factor, O2 * o_factor
    commands = {}
    if shift:
        # An independent one-decade voltage step. Let the machine set pH_P.
        v -= 1.380649e-23 * TEMP / 1.602176634e-19 * math.log(10)
        dph = (
            oxidase.thermodynamic_stall_delta_ph(
                n_H=h,
                q_mM=q,
                qh2_mM=QH2,
                o2_mM=oxygen,
                vm_V=v,
                temperature_K=TEMP,
                standard_concentration_mM=c0,
                potentials=mu if synthetic else None,
            )
            if h
            else -0.6
        )
        assert abs(dph + 0.6) < 1e-12
        commands["ph_p"] = 7.4 - dph
        hp = 1000 * 10 ** -commands["ph_p"]
    x_ref = reference(h, mu, c0, hn, hp, v, q, oxygen)[0]
    assert abs(x_ref - math.log(q_factor**2 / o_factor)) < 1e-12
    raw = MACHINE.build_world_definition(
        preparation=prep,
        **commands,
        qh2_mM=QH2,
        q_mM=q,
        o2_mM=oxygen,
        vm_V=v,
        proton_buffer=buffer,
        k_O2_M=K_O2,
        rate_constant=CAP,
        temperature_K=TEMP,
        standard_concentration_mM=c0,
        potentials=mu if synthetic else None,
    )
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    control = model.Control(*(x[0] for x in control_values(spec, [0.0])))
    obs = model.readouts(state, control, p, xp=np)
    vn, vp = obs.field.potential_V
    assert bool(obs.valid) and abs(vn - vp - v) < 1e-13
    assert [spec.model.species_ids[i] for i in p.cycle_row_species[:5, 0]] == [
        "QH2",
        "O2",
        "Q",
        "H",
        "H",
    ]
    np.testing.assert_array_equal(p.cycle_row_at_n[:5, 0], [True, True, True, True, False])
    scale = CAP * oxygen / (oxygen + 1000 * K_O2) * (QH2 / (QH2 + q)) ** 2
    j_ref = -scale * math.expm1(x_ref / 4)
    err = {}
    for name, fn in (("numpy", partial(probe, xp=np)), ("jax_cpu", compiled)):
        valid, x, j, jp, jm, rows, charge, heat = fn(
            tissue.structure(spec.model), state, control, p, float(vn - vp)
        )
        x, j, jp, jm = map(float, (x, j, jp, jm))
        assert valid and jp > 0 and jm > 0 and 0 <= heat < math.inf
        assert abs(x - x_ref) < 1e-9 and abs(math.log(jp / jm) + x_ref) < 1e-9
        assert abs(j - j_ref) < 1e-9 * scale, (prep, c0, buffer, x, j, j_ref)
        if q_factor**2 != o_factor:
            assert j * x_ref < 0
        else:
            assert abs(j) < 1e-9 * jp
        np.testing.assert_allclose(rows, np.array([-2, -1, 2, -h, h]) * j, rtol=1e-13, atol=0)
        assert math.isclose(float(charge), h * j, rel_tol=1e-13)
        err[name] = dict(
            abs_X=abs(x - x_ref), scaled_rate=abs(j - j_ref) / scale, net_over_forward=j / jp
        )
    return dict(
        prep=prep,
        c0_mM=c0,
        buffer=buffer,
        q_factor=q_factor,
        o_factor=o_factor,
        ph_p=commands.get("ph_p", 7.0),
        voltage_V=v,
        ratio=q / QH2,
        X=x_ref,
        errors=err,
    )


if __name__ == "__main__":
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled and not MACHINE.errors()
    clamps = []
    for h in range(13):
        for pn, pp, v in ((7.4, 7.0, -0.15), (6.5, 7.5, 0.035)):
            a, b = (analytic(h, c, pn, pp, v) for c in (1.0, 1000.0))
            assert abs(a[0] / b[0] - 1) < 2e-13
            if h:
                assert abs(a[1] - b[1]) < 1e-13 and abs(a[2] - b[2]) < 1e-12
            elif clamps:
                assert a[0] == clamps[0]["roots"][0][0]
            clamps.append(dict(h=h, ph_n=pn, ph_p=pp, voltage_V=v, roots=[a, b]))
    runs = []
    for prep, h in GEARS.items():
        bio = oxidase.get_preparation(prep)
        assert bio.parameter_status == "stoichiometry_only" and bio.stoichiometry.get("n_H", 0) == h
        buffers = [False, True]
        if not h:
            buffers.append({"mode": "rapid_proton_buffer"})
        for buffer in buffers:
            for c0 in (1.0, 1000.0):
                for qf, of in ((0.5, 1), (1, 1), (2, 1), (2, 4)):
                    runs.append(world(prep, c0, buffer, qf, of))
                runs.append(world(prep, c0, buffer, 1, 1, shift=True))
    print(json.dumps(dict(clamps=clamps, worlds=runs), indent=2, allow_nan=False))
