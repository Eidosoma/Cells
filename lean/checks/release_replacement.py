"""Reconstruct the FR-38 residue and energy accounts across two producer changes.

Use the compiled R1 history for each departure, then check both event maps
before the new occupant takes its first step. Scope is one neutral gene unit,
fixed volume and no external RNA transport.
"""

import json
import math
from decimal import Decimal, localcontext
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from release_energy import dec, potential_energy
from terminal_release import observed

from cells.definitions import pump_composite_spec as composite
from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from cells.registry.models import get_model
from validation.gene_regulation import kernel, sheet_check, worlds
from validation.tissue import secreted_species_fixtures as sfx


def fixture(policy):
    raw = observed(worlds.r1(0.75, machine=policy, initiation=float(sheet_check.A1["k_I_tx"])), 180)
    templates = [sfx.template(raw, worlds.CELL, name) for name in ("T", "U")]
    templates[1]["amounts_fmol"]["N"] = 1.75
    raw = sfx.with_replacement(
        raw,
        templates,
        [(60.0, worlds.CELL, "T", "cell_0_g1"), (120.0, worlds.CELL, "U", "cell_0_g2")],
    )
    rates = {
        c["route_id"]: c["schedule"][0]["value"]
        for c in raw["experiment"]["polymerisation_controls"]
    }
    kernel.block(raw)["templates"] = [
        dict(template_id=x["id"], rates=dict(rates, tx=s * rates["tx"]))
        for x, s in zip(templates, [0.5, 1], strict=True)
    ]
    return parse_spec(raw), templates


def run_events(policy):
    spec, templates = fixture(policy)
    model = get_model(spec.model)
    row_event, chain_event = model.events
    _, layout = model.initial_values(spec)
    result = run(spec)
    times = np.asarray(result.times)
    np.testing.assert_array_equal(times, np.arange(0, 181, 2))
    history = jax.tree.map(np.asarray, result.history)
    rows = [jax.tree.map(lambda a, i=i: a[i], history) for i in range(len(times))]

    def apply(state, control, p, *, xp=jnp):
        mid, ok = row_event.event(state, control, p, xp=xp)
        post, valid = chain_event.event(mid, control, p, xp=xp)
        return post, ok & valid

    compiled = jax.jit(apply)
    events = []
    for index, template in zip((30, 60), templates, strict=True):
        old = rows[index]
        control = model.CONTROL_TYPE(
            *(v[0] for v in composite.control_values(spec, [float(times[index])]))
        )
        for backend, fn in (("numpy", partial(apply, xp=np)), ("jax", compiled)):
            after, ok = fn(old, control, layout)
            assert bool(ok)
            events.append((index, template, backend, jax.tree.map(np.asarray, after)))
    return spec, rows, events


def scalar(value):
    return dec(np.asarray(value).item())


def counters(state):
    return np.array(
        [
            getattr(state, k)[0]
            for k in ("poly_initiated_fmol", "poly_stage_exits_fmol", "poly_released_fmol")
        ]
    )


def check(spec, rows, events):
    (cell,) = spec.model.cells
    (block,) = (d for d in spec.model.operators if d.law == worlds.POLYMERISATION)
    (chain,) = block.chains
    (pool,) = block.pools
    length = chain.residues
    r = length // chain.stages
    assert length == chain.stages * r
    names = [s.id for s in block.species]
    indices = [list(spec.model.species_ids).index(name) for name in names]
    ref = np.asarray(cell.initial_amount_fmol)
    v = dec(cell.volume_pL)
    c0 = dec(block.c0_mM)
    assert c0 == sheet_check.C_STD_MM and dec(spec.model.temperature_K) == dec(sheet_check.T_K)
    rt = sheet_check.RT
    mu = [dec(x) for x in block.mu_RT]
    mu_res = rt * mu[names.index(chain.product)] / length
    total = dec(pool.machines) * sheet_check.COPY_FMOL
    initial_hold = sum(dec(x) for x in chain.release.initial_copies) * sheet_check.COPY_FMOL
    maxima = {}
    planted = {}

    def compare(name, *terms, energy=False):
        # Use the previous release-energy comparison tolerance and a
        # cumulative binary64 rounding allowance for material balances.
        tol = Decimal("2e-10") if energy else 64 * dec(math.ulp(1.0)) * len(rows)
        limit = tol * sum(map(abs, terms))
        gap = abs(sum(terms))
        assert gap <= limit, (name, gap, limit, terms)
        maxima[name] = max(maxima.get(name, 0.0), float(gap))
        return limit

    def reject(name, gap, limit):
        assert abs(gap) > limit, (name, gap, limit)
        planted[name] = min(planted.get(name, math.inf), float(abs(gap)))

    def amounts(s):
        return [dec(ref[i]) + dec(s.amount_increment[i, 0]) for i in indices]

    def difference(record, s):
        return [dec(record[i, 0]) - dec(s[i, 0]) for i in indices]

    # Declared row energies at 1 M, and independently the mixing component at
    # 1 mM used by replacement. Only the latter is present in its work counter.
    def energy(n):
        assert all(x > 0 for x in n)
        return sum(potential_energy(x, v * c0) + rt * m * x for x, m in zip(n, mu, strict=True))

    def work(n):
        return sum(potential_energy(x, v) for x in n)

    def shifted(n):
        return sum(rt * (m - c0.ln()) * x for m, x in zip(mu, n, strict=True))

    def contents(s):
        w = sum(j * r * dec(x) for j, x in enumerate(s.poly_complexes_fmol[0]))
        h = scalar(s.poly_hold_fmol)
        return w, h

    def inventory(s, row_energy=energy):
        w, h = contents(s)
        return row_energy(amounts(s)) + mu_res * (w + length * h)

    def material(s):
        w, h = contents(s)
        exits = scalar(s.poly_stage_exits_fmol)
        released = sum(dec(x) for x in s.poly_hold_released_fmol.flat)
        removed = scalar(s.poly_rep_residues_removed_fmol)
        held_out = scalar(s.poly_rep_hold_removed_fmol)
        compare(
            "residues_fmol",
            r * exits,
            length * initial_hold,
            -w,
            -length * h,
            -length * released,
            -removed,
            -length * held_out,
        )
        engaged = sum(dec(x) for x in s.poly_complexes_fmol.flat)
        compare(
            "machines_fmol",
            scalar(s.poly_free_machines_fmol),
            engaged,
            h if chain.release.machine == "held" else Decimal(0),
            -total,
        )

    event_output = []
    exchange = {}
    event_standard = {}
    for i, template, backend, s in events:
        a = rows[i]
        assert int(s.generation[0]) == int(a.generation[0]) + 1 == int(s.poly_rep_applied[0])
        assert not np.any(s.poly_complexes_fmol) and not np.any(s.poly_hold_fmol)
        assert not np.any(s.replacement_charge_C) and not np.any(s.electrode_work_pJ)
        for key in (
            "poly_chain_heat_pJ",
            "poly_release_heat_pJ",
            "poly_degradation_heat_pJ",
            "poly_dissipated_energy_pJ",
            "poly_standard_energy_pJ",
        ):
            np.testing.assert_array_equal(getattr(s, key), getattr(a, key))
        material(s)
        w, h = contents(a)
        assert w > 0 and h > 0

        def delta(key, s=s, a=a):
            return scalar(getattr(s, key)) - scalar(getattr(a, key))

        out = difference(s.replacement_removed_fmol, a.replacement_removed_fmol)
        inc = difference(s.replacement_supplied_fmol, a.replacement_supplied_fmol)
        for name, old, new, sent, received in zip(
            names, amounts(a), amounts(s), out, inc, strict=True
        ):
            compare("withdrawal_fmol", sent, -old)
            compare("arrival_fmol", received, -new)
            compare("template_fmol", new, -dec(template["amounts_fmol"][name]))

        transit = delta("poly_rep_residues_removed_fmol")
        attached = delta("poly_rep_hold_removed_fmol")
        compare("unfinished_fmol", transit, -w)
        compare("hold_fmol", attached, -h)
        chain_out = delta("poly_rep_removed_energy_pJ")
        compare("exported_chain_pJ", chain_out, -mu_res * (w + length * h), energy=True)
        mix = delta("replacement_free_energy_pJ")
        compare("replacement_mixing_pJ", mix, work(out) - work(inc), energy=True)
        correction = shifted(inc) - shifted(out)
        booked = mix + correction - chain_out
        from_rows = energy(inc) - energy(out) - chain_out
        step = inventory(s) - inventory(a)
        limit = compare("event_pJ", step, -from_rows, energy=True)
        converted_limit = compare("converted_event_pJ", step, -booked, energy=True)
        reject("missing_hold_pJ", step - from_rows - mu_res * length * h, limit)
        reject("missing_transit_pJ", step - from_rows - mu_res * w, limit)
        reject(
            "wrong_reference_pJ",
            step - booked - rt * c0.ln() * (sum(inc) - sum(out)),
            converted_limit,
        )
        # The saved next state has already advanced a full time step. Only
        # replacement counters should still match the immediate event output.
        for key in (
            "replacement_free_energy_pJ",
            "replacement_removed_fmol",
            "replacement_supplied_fmol",
            "poly_rep_removed_energy_pJ",
            "poly_rep_residues_removed_fmol",
            "poly_rep_hold_removed_fmol",
            "poly_rep_chain_departed_fmol",
            "poly_rep_chain_birth_fmol",
        ):
            np.testing.assert_allclose(
                getattr(rows[i + 1], key), getattr(s, key), rtol=64 * math.ulp(1.0), atol=0
            )
        np.testing.assert_array_equal(counters(a), counters(s))
        np.testing.assert_array_equal(s.poly_rep_chain_birth_fmol[0], counters(a))
        born = counters(rows[i - 30])
        np.testing.assert_array_equal(s.poly_rep_chain_departed_fmol[0], counters(a) - born)
        if i == 60:
            assert np.all(s.poly_rep_chain_departed_fmol[0] != counters(a))
        if backend == "jax":
            exchange[i] = from_rows
            event_standard[i] = correction - chain_out
        event_output.append(
            dict(
                backend=backend,
                time_s=i * spec.execution.dt,
                transit_fmol=float(w),
                hold_fmol=float(h),
                chain_out_pJ=float(chain_out),
                mixing_change_pJ=float(mix),
                row_standard_correction_pJ=float(correction),
                inventory_change_pJ=float(step),
                event_error_pJ=float(step - from_rows),
            )
        )

    assert set(exchange) == {30, 60}
    start = inventory(rows[0])
    standard_start = inventory(rows[0], shifted)
    assert tuple(spec.model.species_ids) == ("K", "Y", *names)
    for i, s in enumerate(rows):
        assert not np.any(s.amount_increment[:2])
        material(s)
        net = sum(change for k, change in exchange.items() if k < i)
        heat = scalar(s.poly_dissipated_energy_pJ)
        assert heat >= 0 and (i == 0 or heat >= scalar(rows[i - 1].poly_dissipated_energy_pJ))
        compare("trajectory_pJ", inventory(s) - start, heat, -net, energy=True)
        # Only between-event changes accrue to the polymerisation ledger.
        std = (
            inventory(s, shifted)
            - standard_start
            - sum(x for k, x in event_standard.items() if k < i)
        )
        compare("standard_pJ", std, -scalar(s.poly_standard_energy_pJ), energy=True)
    parts = [dec(rows[i + 1].poly_rep_chain_departed_fmol[0, 1]) for i in (30, 60)]
    partial_exits = scalar(rows[-1].poly_stage_exits_fmol) - scalar(rows[60].poly_stage_exits_fmol)
    compare("generations_fmol", *parts, partial_exits, -scalar(rows[-1].poly_stage_exits_fmol))
    return dict(
        samples=len(rows),
        events=event_output,
        max_abs_residuals=maxima,
        minimum_rejected_gaps=planted,
    )


if __name__ == "__main__":
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    with localcontext() as ctx:
        ctx.prec = 65
        results = {policy: check(*run_events(policy)) for policy in ("returned", "held")}
    print(json.dumps(dict(passed=True, policies=results), indent=2, allow_nan=False))
