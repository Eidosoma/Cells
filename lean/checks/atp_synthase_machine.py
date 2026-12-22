"""Compare the declared ATP synthase assembly with the exact cycle at a voltage clamp.

Run on D539 or later with CPU JAX x64 and the water-aware helpers. The default
matrix tests ordinary inputs. --limits adds diagnostics for the public builders
and helpers. A discrepancy in either selection yields a nonzero exit status.
"""

import argparse
import json
import math
from decimal import Decimal, localcontext
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.specs import ConfigError, parse_spec
from cells.definitions.surface_pump_v3_spec import control_values
from cells.kinds import transporter
from cells.machines import atp_synthase as synthase
from cells.models import surface_pump_v3 as tissue
from cells.registry import machines, species_registry
from cells.registry.models import get_model

MACHINE = machines.active().lookup("cells.machine.atp_synthase@1")
# Counts are structural priors. The structural and functional sources have
# different roles in the four-preparation table in PROGRESS.md.
PREPS = {
    "yeast_mito_c10": (10, 4932, "10.1073/pnas.1202799109", "2XOK"),
    "bacillus_ps3_c10": (10, 2334, "10.1073/pnas.1700801114", "6N2Y"),
    "bovine_mito_c8": (8, 9913, "10.1073/pnas.1011099107", "2XND"),
    "spinach_chloroplast_c14": (14, 3562, "10.1073/pnas.0708356105", "2W5J"),
}
LOAD = dict(atp_mM=3.0, adp_mM=0.9, pi_mM=4.5, h_n_mM=1000 * 10**-7.4)
HP = 1000 * 10**-6.8
TEMP = 310.0


def reference(h, a, c0, water):
    """Independent signed chemical-potential sum, with elementary SI constants."""
    mu = species_registry.potential_set_values(
        "cells.potential_set.beard2005@1", temperature_K=TEMP, standard_concentration_mM=c0
    )
    with localcontext() as ctx:
        ctx.prec = 60
        thermal = Decimal("1.380649e-23") * Decimal(TEMP) / Decimal("1.602176634e-19")
        rows = [
            ("ATP", a, LOAD["atp_mM"]),
            ("Pi", -a, LOAD["pi_mM"]),
            ("ADP", -a, LOAD["adp_mM"]),
            ("H", h - a, LOAD["h_n_mM"]),
            ("H", -h, HP),
        ]
        chemical = sum(
            nu * (Decimal(mu[name]) + Decimal(c).ln() - Decimal(c0).ln()) for name, nu, c in rows
        )
        chemical += a * (Decimal(water).ln() - Decimal(c0).ln())
        return float(-thermal * chemical / h), float(thermal)


def rates(structure, state, p, control, voltage, *, xp):
    # Read free protons through the same hook as a native stage. Stored
    # proton amounts include bound ligand in the buffered worlds.
    read, ok = tissue._stage_read(state, p, tissue._kinds(structure), xp=xp)
    obs = transporter.probe(read, xp.stack((voltage, 0.0)), control, p, xp=xp)
    return (
        ok & obs.populations.valid[0],
        obs.modes.x[0, 0],
        obs.rows.rate[2, 0],
        obs.modes.j[0, 0],
        obs.modes.j_plus[0, 0],
        obs.modes.j_minus[0, 0],
    )


compiled = jax.jit(partial(rates, xp=jnp), static_argnums=0)


def assemble(spec, h, a, share, implicit, held, target):
    impl = get_model(spec.model)
    state, p = impl.initial_values(spec)
    control = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
    expected = [
        ("ADP", True, -a, False),
        ("Pi", True, -a, False),
        ("ATP", True, a, False),
        ("H", True, h - a, False),
        ("H", False, -h, False),
    ]
    if not implicit:
        expected.append(("Water", False, a, held))
    actual = [
        (
            spec.model.species_ids[p.cycle_row_species[i, 0]],
            p.cycle_row_at_n[i, 0],
            p.cycle_nu[0, i, 0],
            p.cycle_row_held[i, 0],
        )
        for i in np.flatnonzero(p.cycle_row_present[:, 0])
    ]
    assert actual == expected, actual
    assert p.cycle_charge_moved[0, 0] == -h and p.cycle_mono_share[0, 0] == share
    ro = impl.readouts(state, control, p, xp=np)
    assert bool(ro.valid)
    vn, vp = ro.field.potential_V
    assert abs(vn - vp - target) <= 1e-13
    return tissue.structure(spec.model), state, p, control, float(vn - vp)


def run_case(prep, h, share, buffered, held, c0, water, *, implicit=False):
    a = 3 if prep else 1
    gear = dict(n_H=h, n_ATP=a)
    options = (
        dict(preparation=prep)
        if prep
        else dict(law="single_atp" if implicit else "multi_atp", **gear)
    )
    load = dict(**LOAD, temperature_K=TEMP, standard_concentration_mM=c0)
    if not implicit:
        load["water_p_mM"] = water
    root, thermal = reference(h, a, c0, water)
    clamp = dict(**load, **gear, explicit_water=not implicit)
    v = synthase.thermodynamic_stall_potential_V(**clamp, h_p_mM=HP)
    ph = synthase.thermodynamic_stall_delta_ph(**clamp, vm_V=root)
    assert abs(v - root) < 1e-13 and abs(ph - 0.6) < 1e-12
    config = dict(
        **load,
        **options,
        vm_V=root,
        h_p_mM=HP,
        affinity_share=share,
        held_water=held,
        proton_buffer=buffered,
    )
    spec = parse_spec(MACHINE.build_world_definition(**config))
    structure, state, p, ctl, vm = assemble(spec, h, a, share, implicit, held, root)
    errors = {}
    for name, fn in (("numpy", partial(rates, xp=np)), ("jax_cpu", compiled)):
        largest = 0.0
        for offset in (-0.001, 0.0, 0.001):
            valid, x, atp, j, plus, minus = fn(structure, state, p, ctl, vm + offset)
            assert bool(valid) and float(plus) > 0 and float(minus) > 0
            x, atp, j = map(float, (x, atp, j))
            # Bound the residual in units of RT, independently of rate scale.
            error = abs(x - h * offset / thermal)
            assert error <= 1e-9, (prep, buffered, name, offset, x)
            assert abs(x + math.log(float(plus) / float(minus))) < 1e-11
            assert math.isclose(atp, a * j, rel_tol=1e-13)
            if offset:
                assert atp * offset < 0
            else:
                assert abs(j) <= 1e-9 * float(plus)
            largest = max(largest, error)
        errors[name] = largest
    return dict(
        preparation=prep,
        h=h,
        a=a,
        share=share,
        buffered=buffered,
        held=held,
        implicit=implicit,
        c0_mM=c0,
        water_mM=water,
        stall_V=v,
        delta_ph=ph,
        reference_V=root,
        max_abs_X_error=errors,
    )


def ordinary():
    assert not MACHINE.errors()
    for key, (h, taxon, doi, pdb) in PREPS.items():
        bio = synthase.get_preparation(key)
        assert (bio.c_ring_subunits, bio.taxon_id, bio.doi) == (h, taxon, doi)
        assert dict(bio.stoichiometry) == {"n_H": h, "n_ATP": 3}
        assert bio.parameter_status == "stoichiometry_only"
        assert f"PDB:{pdb}" in bio.citation
        for buffered in (False, True):
            for share, held, c0, water in (
                (1, True, 1000.0, 1000.0),
                (3, False, 1000.0, 500.0),
                (8, True, 1.0, 1.0),
            ):
                yield run_case(key, h, share, buffered, held, c0, water)
    for buffered in (False, True):
        for implicit, water in ((True, 1000.0), (False, 1000.0), (False, 500.0)):
            yield run_case(None, 3, 1, buffered, True, 1000.0, water, implicit=implicit)


def refusal(label, fn, **kwargs):
    try:
        fn(**kwargs)
    except ConfigError as exc:
        return dict(case=label, refusal=str(exc), ok="water" in str(exc).lower())
    return dict(case=label, ok=False)


def water_conventions():
    """Check both helper equations, varying water without changing any fitted load."""
    gear = dict(n_H=3, n_ATP=1)
    for c0 in (1.0, 1000.0):
        load = dict(**gear, **LOAD, temperature_K=TEMP, standard_concentration_mM=c0)
        mu = synthase.default_standard_potentials(temperature_K=TEMP, standard_concentration_mM=c0)
        mu["Water"] = math.log(2.0)
        root, thermal = reference(3, 1, c0, c0)
        # The implicit helper ignores the table's water entry. Under the explicit
        # convention halving water cancels the imposed +ln(2) standard potential.
        for explicit, fraction in ((False, 1.0), (True, 1.0), (True, 0.5)):
            args = dict(**load, explicit_water=explicit, water_p_mM=fraction * c0, potentials=mu)
            v = synthase.thermodynamic_stall_potential_V(**args, h_p_mM=HP)
            ph = synthase.thermodynamic_stall_delta_ph(**args, vm_V=root)
            addition = math.log(2.0) if explicit and fraction == 1.0 else 0.0
            dv = -thermal * addition / 3
            dph = addition / (3 * math.log(10.0))
            yield dict(
                case="water_potential",
                c0_mM=c0,
                explicit=explicit,
                fraction=fraction,
                delta_V=v - root,
                delta_ph_shift=ph - 0.6,
                ok=abs(v - root - dv) < 1e-13 and abs(ph - 0.6 - dph) < 1e-12,
            )
    bad = dict(**gear, **LOAD, explicit_water=False, water_p_mM=500.0)
    yield refusal("implicit_voltage", synthase.thermodynamic_stall_potential_V, **bad, h_p_mM=HP)
    yield refusal("implicit_delta_ph", synthase.thermodynamic_stall_delta_ph, **bad)
    nonunit = dict(synthase.default_standard_potentials(), Water=math.log(2.0))
    for key, value in (("water_n_mM", 500.0), ("held_water", False), ("potentials", nonunit)):
        yield refusal(key, MACHINE.build_world_definition, law="single_atp", **{key: value})


def limits():
    yield refusal(
        "implicit_water",
        MACHINE.build_world_definition,
        law="single_atp",
        n_H=3,
        n_ATP=1,
        **LOAD,
        h_p_mM=HP,
        water_p_mM=500.0,
    )
    # In this control all four varying activities cancel, the free proton
    # activities are 1, and the standard chemical potentials vanish.
    mu = dict.fromkeys(("ATP", "ADP", "Pi", "H", "Water"), 0.0)
    for c in (1.0, 1e-200, 1e200):
        load = dict(
            n_H=10, n_ATP=3, atp_mM=c, adp_mM=c, pi_mM=c, water_p_mM=c, h_n_mM=1000.0, potentials=mu
        )
        for label, fn, kw in (
            ("V", synthase.thermodynamic_stall_potential_V, dict(h_p_mM=1000.0)),
            ("delta_ph", synthase.thermodynamic_stall_delta_ph, dict(vm_V=0.0)),
        ):
            row = dict(case="balanced_load", helper=label, mM=c, expected=0.0)
            try:
                result = fn(**load, **kw)
            except (ArithmeticError, ValueError) as exc:
                yield dict(row, error=repr(exc), ok=False)
            else:
                yield dict(
                    row,
                    result=result if math.isfinite(result) else str(result),
                    ok=abs(result) < 1e-12,
                )

    # Isolate the proton gradient. The reaction quotient 1 / [H+]_N
    # remains representable here, while the ratio between sides does not.
    for hn, hp in ((1e150, 1e-200), (1e-200, 1e150)):
        thermal = 1.380649e-23 * TEMP / 1.602176634e-19
        expected = thermal * (math.log(hp) - 0.7 * math.log(hn))
        row = dict(case="proton_ratio", h_n_mM=hn, h_p_mM=hp, expected_V=expected)
        try:
            v = synthase.thermodynamic_stall_potential_V(
                n_H=10,
                n_ATP=3,
                atp_mM=1.0,
                adp_mM=1.0,
                pi_mM=1.0,
                temperature_K=TEMP,
                h_n_mM=hn,
                h_p_mM=hp,
                potentials=mu,
                standard_concentration_mM=1.0,
            )
        except (ArithmeticError, ValueError) as exc:
            yield dict(row, error=repr(exc), ok=False)
        else:
            yield dict(
                row, result_V=v if math.isfinite(v) else str(v), ok=abs(v - expected) < 1e-12
            )

    # Positive inputs outside the representable range for the product
    # should be refused before an inactive or nonfinite population is emitted.
    for factor in (1e-200, 1e200):
        kw = dict(rate_constant=factor, abundance=factor)
        row = dict(case="unrepresentable_capacity", **kw)
        try:
            capacity = MACHINE.build_transporter(**kw)["capacity_fmol_s"]
        except ConfigError as exc:
            yield dict(row, refusal=str(exc), ok="abundance" in str(exc))
            continue
        row["capacity"] = capacity if math.isfinite(capacity) else str(capacity)
        try:
            parse_spec(MACHINE.build_world_definition(**kw))
        except ValueError as exc:
            row["world_refusal"] = str(exc)
        yield dict(row, ok=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limits", action="store_true")
    args = parser.parse_args()
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    cases = list(ordinary())
    boundaries = list(limits()) if args.limits else []
    water = list(water_conventions()) if args.limits else []
    passed = all(row["ok"] for row in boundaries + water)
    print(
        json.dumps(
            dict(
                machine=synthase.DECLARED_ID,
                ordinary=cases,
                limits=boundaries,
                water=water,
                passed=passed,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    raise SystemExit(0 if passed else 1)
