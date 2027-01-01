"""Compiled general-closure and P-side boundary tests split from test_cycle_kind.py."""

import copy
import dataclasses
import math

import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.definitions.surface_pump_v3_spec import control_values
from cells.execution.errors import NumericalError
from cells.kinds import transporter
from cells.laws.cycles import electroneutral_symport_reversible_tanh as salt
from cells.laws.cycles import ion_rotary_step
from cells.laws.cycles import na_k_2anion_symport_reversible_tanh as nkcc
from cells.laws.cycles import sodium_calcium_exchange_symmetric_barrier as na_ca
from cells.laws.electrochemistry import F, R
from cells.laws.pumps import atp_transporter_v2 as atp_pump
from cells.registry import laws as law_registry
from cells.registry.models import get_model
from tests.unit import test_transporter_kind as tk
from tests.unit.test_cycle_kind import (
    P_ACID,
    TEST_LAWS,
    add_species,
    closure_fuel_world,
    closure_scoped,
    core_world,
    largest,
    lumen_acid_world,
    na_ca_case,
    na_ca_start,
    nkcc_case,
    own,
    own_rate,
    p_redox,
    p_redox_scoped,
    p_redox_world,
    potentials_for,
    pump_case,
    reference,
    rotary,
    row_sums,
    salt_case,
    shaft,
)


def test_moved_fuel_at_a_general_closures_proton_row_runs_and_its_energy_closes():
    """K1, §5.2's one exception: fuel may move at a node whose proton row moves where a general
    binding closure holds that row. Four steps of a population hydrolysing ATP at the cell, whose
    H the general closure holds: the cycles run, the cell's ATP, ADP, Pi and H totals change by
    their counts, and every ledger closes, the energy ledger with the population's standard part,
    the closure's S_c and @3's ideal terms (the binding owner's split). Planted, each refused at
    the definition by §5.2's boundary: version 1's buffer at the cell; a general closure that
    declares no proton row; the population's N at the bath, where the closure holds nothing; and
    the built-in neutral law on lumped finite fuel at the cell (no base forms). Planted too,
    stepped once: the population's g° shifted by 1 (its heat then booked from a wrong x, RT per
    cycle, a fifth of a proton's standard part counted twice), which the energy ledger refuses.
    The population names H for K4's readouts: at the buffered cell, delta p's proton term is
    (RT/F) ln(h_bath / h_cell) of the closure's free h, about -12 mV, not of the stored totals,
    about -357 mV (@3's observations at the start)."""

    def run(spec, impl, p, steps=4):
        state, _ = impl.initial_values(spec)
        control = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
        states = [state]
        for _ in range(steps):
            state, valid = impl.imex_step(state, spec.execution.dt, control, p, xp=np)
            assert bool(valid)
            states.append(state)
        history = impl.STATE_TYPE(*(np.stack(v) for v in zip(*states, strict=True)))
        impl.check_values(history, spec, steps=np.arange(len(states)))  # Every ledger closes.
        return states

    from cells.kinds import proton_buffer

    raw = closure_fuel_world()
    raw["model"][transporter.MODEL_KEY][0]["proton_readout"] = "H"  # K4's readouts too.
    with closure_scoped():
        spec = parse_spec(raw)
        impl = get_model(spec.model)
        _, p = impl.initial_values(spec)
        states = run(spec, impl, p)
        history = impl.STATE_TYPE(*(np.asarray(v)[None] for v in states[0]))
        observed = impl.observe_history(np.zeros(1), history, p, [0.0], spec)
        read, read_ok = proton_buffer.stage_read(states[0], p, xp=np)
        shifted = p._replace(cycle_standard_RT=p.cycle_standard_RT + 1.0)
        with pytest.raises(NumericalError, match="energy"):  # Planted: the ledger sees it.
            run(spec, impl, shifted, steps=1)
        for planted in (
            dict(closure="version 1"),
            dict(closure="no proton row"),
            dict(n_end="b"),  # The fuel and H at the bath, where the closure holds nothing.
            dict(lumped=True),  # A law without base forms at the closure's node.
        ):
            with pytest.raises(ConfigError, match="§5.2's boundary"):
                parse_spec(closure_fuel_world(**planted))
    cycles = float(states[-1].cycle_count[0, 0])
    assert cycles > 0
    ids = list(spec.model.species_ids)
    moved = states[-1].amount_increment[:, 0] - states[0].amount_increment[:, 0]
    for species, n in (("ATP", -1), ("ADP", 1), ("Pi", 1), ("H", 1)):
        assert moved[ids.index(species)] == pytest.approx(n * cycles, rel=1e-9), species

    def h_ratio(s):  # h at the bath over h at the cell, of state s's H rows.
        h = ids.index("H")
        cell = (p.amount_reference + s.amount_increment)[h, 0] / p.volume[0]
        bath = (p.extracellular_amount_reference + s.extracellular_amount_increment)[h, 0]
        return bath / p.extracellular_volume[0] / cell

    assert bool(read_ok)
    delta_p = observed.cycle_proton_motive_force_V[0][0]
    term = float(delta_p - observed.cycle_membrane_potential_V[0][0])
    rt_f = R * spec.model.temperature_K / F
    assert term == pytest.approx(rt_f * math.log(h_ratio(read)), rel=1e-9)  # Free h.
    assert term - rt_f * math.log(h_ratio(states[0])) > 0.3  # Not the stored totals' (planted).
    # K3b, at the start (no step): with ATP a binder of the closure, ATP's material slope runs
    # through the closure's derivative, its own D and free h's through the inhibition, and bounds
    # the central difference of its rate against its stored total; planted: through the free
    # amount instead (too tight by total over free) and through D's diagonal alone (too loose).
    with closure_scoped():
        spec = parse_spec(closure_fuel_world(binder=True))
        impl = get_model(spec.model)
        state, p = impl.initial_values(spec)
        control = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
        volts = potentials_for(p, 0.0, 0.0)

        def flux(s):
            read, ok = proton_buffer.stage_read(s, p, xp=np)
            assert bool(ok)
            return float(transporter._evaluate(read, volts, control, p, xp=np).j[0, 0]), read

        j, read = flux(state)
        slopes, _ = transporter._material_slopes(read, volts, control, p, xp=np)
        e = transporter._evaluate(read, volts, control, p, xp=np)
        d, held = proton_buffer.free_log_sensitivity(read, p, xp=np)
    ids = list(spec.model.species_ids)
    a, h = ids.index("ATP"), ids.index("H")
    assert bool(held[a, 0]) and bool(held[h, 0]) and j > 0
    total = float((p.amount_reference + state.amount_increment)[a, 0])
    delta = 1e-4 * total  # Its curvature error ~1e-8; the closure's solve noise far below.
    moved = {}
    for sign in (1, -1):
        shifted = state.amount_increment.copy()
        shifted[a, 0] += sign * delta
        moved[sign], _ = flux(state._replace(amount_increment=shifted))
    central = abs(moved[1] - moved[-1]) / (2 * delta)  # |dJ/dn_ATP| at the cell (1/s)
    k = 0  # Row 0 is ATP at N, the cell.
    g = np.abs(e.d_j_d_ln_c[0, :, 0])  # Rows ATP, ADP, Pi, H.
    through = g[0] * abs(d[a, a, 0]) + g[3] * abs(d[h, a, 0])  # ATP's own term and free h's.
    assert float(slopes[k, 0]) == pytest.approx(through, rel=1e-12)
    assert float(slopes[k, 0]) == pytest.approx(central, rel=1e-5)  # The terms add: exact here.
    free = float((p.amount_reference + read.amount_increment)[a, 0])
    assert g[0] / free > 2.0 * central  # Planted: through the free amount, too tight.
    assert g[0] * abs(d[a, a, 0]) < 0.97 * central  # Planted: D's diagonal alone, too loose.


def test_a_mode_converting_cytochrome_c_at_p_moves_bounds_and_books_it_there():
    """K3: a mode that changes a species at P without changing it at N. Admitted, with its P rows
    through §5.2's admission at the closure's H row (planted: the law without base forms is
    refused there). At the start: the material term bounds the charged Cox+ row at P, its slope
    |nu dJ/dn| from the evaluation's own derivative (planted: without K3's rows the cell's term is
    far smaller); the membrane flux reads every P-side change as a crossing, so its charge is the
    patch's current, -q J outward with N at the bath. Four steps: the P rows move at the cell by
    their counts and every ledger closes, the energy ledger with the conversions' standard parts
    (planted: the P-side change booked at N, which the cell's material ledger refuses; and, stepped
    once, the population's g° shifted by 1, which the energy ledger refuses)."""

    def run(impl, spec, p, control, steps=4):
        state, _ = impl.initial_values(spec)
        states = [state]
        for _ in range(steps):
            state, valid = impl.imex_step(state, spec.execution.dt, control, p, xp=np)
            assert bool(valid)
            states.append(state)
        history = impl.STATE_TYPE(*(np.stack(v) for v in zip(*states, strict=True)))
        impl.check_values(history, spec, steps=np.arange(len(states)))  # Every ledger closes.
        return states, history

    with p_redox_scoped():
        spec = parse_spec(p_redox_world())
        impl = get_model(spec.model)
        _, p = impl.initial_values(spec)
        control = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
        states, history = run(impl, spec, p, control)
        shifted = p._replace(cycle_standard_RT=p.cycle_standard_RT + 1.0)
        with pytest.raises(NumericalError, match="energy"):  # Planted: the ledger sees it.
            run(impl, spec, shifted, control, steps=1)
    with p_redox_scoped(law=p_redox(forms=None)), pytest.raises(ConfigError, match="base forms"):
        parse_spec(p_redox_world())
    booked_at_n = dataclasses.replace(
        transporter.TRANSPORTER,
        ledger_terms=lambda state, p, *, xp: transporter.ledger_terms(
            state, p._replace(cycle_row_at_n=xp.ones_like(p.cycle_row_at_n)), xp=xp
        ),
    )
    from cells.kinds import proton_buffer

    with p_redox_scoped(booked_at_n, proton_buffer.PROTON_BUFFER):  # Planted: P booked at N.
        with pytest.raises(NumericalError, match="accounting failed: local"):
            get_model(spec.model).check_values(history, spec, steps=np.arange(len(states)))
    entry = dict(impl.structure.kinds)[transporter.KIND_ID]
    assert entry.end_chemistry and "cycle_row_end_chemistry" in type(p)._fields
    ids, k = list(spec.model.species_ids), 2  # Row 2 is Cox at P.
    potentials = potentials_for(p, 0.0, 0.0)
    read, read_ok = proton_buffer.stage_read(states[0], p, xp=np)  # Free h at the cell.
    assert bool(read_ok)
    e = transporter._evaluate(read, potentials, control, p, xp=np)
    amount = (p.amount_reference + read.amount_increment)[ids.index("Cox"), 0]
    slope = abs(2.0 * float(e.d_j_d_ln_c[0, k, 0])) / float(amount)
    term = transporter.material_term(read, potentials, control, p, xp=np)
    assert float(term[0]) == pytest.approx(slope, rel=1e-12)  # The cell's term is Cox's slope.
    without = p._replace(cycle_row_end_chemistry=np.zeros_like(p.cycle_row_end_chemistry))
    assert float(transporter.material_term(read, potentials, control, without, xp=np)[0]) < (
        1e-3 * slope
    )
    rates = transporter.rates(read, potentials, control, p, xp=np)
    j = float(rates.derivatives["cycle_count"][0, 0])
    charge = float(np.sum(np.asarray(spec.model.valence) * rates.membrane_flux[:, 0]))
    assert j > 0 and charge == pytest.approx(-2.0 * j, rel=1e-12)  # q = 2, outward is P to N.
    cycles = float(states[-1].cycle_count[0, 0])
    moved = states[-1].amount_increment[:, 0] - states[0].amount_increment[:, 0]
    for species, n in (("Cox", -2), ("Cred", 2), ("H", 4)):
        assert moved[ids.index(species)] == pytest.approx(n * cycles, rel=1e-9), species


@pytest.mark.parametrize("closure_at_lumen", (True, False))
def test_p_at_a_finite_outside_node_books_and_bounds_with_and_without_a_closure(closure_at_lumen):
    """K3b (b), host P's orientation: N at the cell, P at FR-4's lumen, a finite outside node. Two
    steps of an acid releasing H+ at P only: the lumen's rows move by their counts and every ledger
    closes. The H row it changes at P only is bounded through the closure's derivative where the
    closure holds the lumen's H, by sum_i |dJ/d ln c_i| |D_iH| and far below its free amount's
    slope (the buffer's capacity), and through the free amount where it does not."""
    from cells.kinds import proton_buffer

    laws = law_registry.BUILTIN.extended(*TEST_LAWS, P_ACID)
    with tk.scoped(*tk.CHARGED_KINDS), law_registry.scope(laws):
        spec = parse_spec(lumen_acid_world(closure_at_lumen))
        impl = get_model(spec.model)
        state, p = impl.initial_values(spec)
        control = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
        states = [state]
        for _ in range(2):
            state, valid = impl.imex_step(state, spec.execution.dt, control, p, xp=np)
            assert bool(valid)
            states.append(state)
        history = impl.STATE_TYPE(*(np.stack(v) for v in zip(*states, strict=True)))
        impl.check_values(history, spec, steps=np.arange(len(states)))  # Every ledger closes.
        read, read_ok = proton_buffer.stage_read(states[0], p, xp=np)
        volts = potentials_for(p, 0.0, 0.0)
        slopes, row_node = transporter._material_slopes(read, volts, control, p, xp=np)
        e = transporter._evaluate(read, volts, control, p, xp=np)
        d, held = proton_buffer.free_log_sensitivity(read, p, xp=np)
    ids = list(spec.model.species_ids)
    n = len(spec.model.cells)
    o = [x.id for x in spec.model.extracellular].index("lumen_0")
    cycles = float(states[-1].cycle_count[0, 0])
    before, after = (s.extracellular_amount_increment[:, o] for s in (states[0], states[-1]))
    assert bool(read_ok) and cycles > 0
    for species, count in (("HA", -1), ("A", 1), ("H", 1)):
        moved = after[ids.index(species)] - before[ids.index(species)]
        assert moved == pytest.approx(count * cycles, rel=1e-9), species
    k, h = 2, ids.index("H")  # Row 2 is H at P, the lumen.
    assert int(row_node[k, 0]) == n + o and bool(held[h, n + o]) == closure_at_lumen
    g = np.abs(e.d_j_d_ln_c[0, :, 0])
    free_h = float((p.extracellular_amount_reference + read.extracellular_amount_increment)[h, o])
    by_amount = g[k] / free_h
    slope = float(slopes[k, 0])
    if closure_at_lumen:
        through = sum(g[i] * abs(d[ids.index(s), h, n + o]) for i, s in enumerate(("HA", "A", "H")))
        assert slope == pytest.approx(through, rel=1e-12) and 0 < slope < 1e-2 * by_amount
    else:
        assert slope == pytest.approx(by_amount, rel=1e-12) and slope > 0


def test_the_four_laws_read_a_closures_free_rows():
    """Beside two binders that the general closure holds at the cell, one of calcium (0.1 mM, K_d 1
    uM: the free calcium is 1/84 of the total) and one of potassium (100 mM, K_d 60 mM: 0.6 of it),
    the exchange, the pump, the symport of two anions and the calcium salt each read the free ion
    and move the total's base row: x is the free concentration's, and one step takes their cycles
    from the totals and closes every ledger. The material term's rates run through the closure's
    derivative d ln c_free / dn_total, its closed form for one binder. Planted: x at the stored
    totals; the derivative left out, over ten times too tight; and, each refused at the closure's
    rows, a copy of each law without the read and one without base forms."""
    from cells.kinds import proton_buffer

    binders = dict(Ca=("B", 2e-4, 1e-3, 0.1), K=("D", 90.0, 60.0, 100.0))  # Free, K_d, binder: mM.
    total = {s: free + at * free / (free + k_d) for s, (_, free, k_d, at) in binders.items()}
    cases = dict(
        exchange=na_ca_case((0.5, 20.0, 1e-3)),
        pump=pump_case("Ca", 1, (1e-3, 1e-3, 0.1)),
        NKCC=nkcc_case(0.5, "symport_0"),
        salt=salt_case(("Ca", "M", 1, 2), 1e-3, "symport_1"),
    )

    def world(*entries):
        cell = {s: total[s] for s in binders}
        raw = core_world(*entries, mM=dict(cell_0=cell, bath_0=dict(Ca=1.8)))
        m = raw["model"]
        for s, (binder, _, k_d, at) in binders.items():
            row = next(e for e in m["species"] if e["id"] == s)
            row["standard_mu_RT"] = 0.0
            add_species(raw, binder, -2, 0.0, {"cell_0": at, "bath_0": 1e-9})
            bound = dict(id=f"{s}{binder}", counts={s: 1}, standard_mu_RT=math.log(k_d))
            m["species"][-1]["forms"] = [bound]
        m[proton_buffer.MODEL_KEY] = [
            dict(
                read_id="cells.binding.rapid_binding@1",
                ligand_rows=list(binders),
                binders={"cell_0": [b for b, *_ in binders.values()]},
                k_on_per_mM_s={b: {s: 1e6} for s, (b, *_) in binders.items()},
            )
        ]
        return raw

    unread = [
        dataclasses.replace(na_ca.LAW, law_id="seamtest.cycle.na_ca_unread@1", reads=()),
        dataclasses.replace(atp_pump.LAW, law_id="seamtest.cycle.pump_unread@1", reads=()),
        dataclasses.replace(nkcc.LAW, law_id="seamtest.cycle.nkcc_unread@1", reads=()),
        dataclasses.replace(salt.LAW, law_id="seamtest.cycle.salt_unread@1", reads=()),
    ]
    formless = [
        dataclasses.replace(na_ca.LAW, law_id="seamtest.cycle.na_ca_formless@1", forms=None),
        dataclasses.replace(atp_pump.LAW, law_id="seamtest.cycle.pump_formless@1", forms=None),
        dataclasses.replace(nkcc.LAW, law_id="seamtest.cycle.nkcc_formless@1", forms=None),
        dataclasses.replace(salt.LAW, law_id="seamtest.cycle.salt_formless@1", forms=None),
    ]
    raw = world(*(c.entry for c in cases.values()))
    laws = law_registry.BUILTIN.extended(*unread, *formless)
    with tk.scoped(*tk.CHARGED_KINDS), law_registry.scope(laws):
        spec, impl, state, p, control = na_ca_start(raw)
        volts = np.asarray(impl.readouts(state, control, p, xp=np).field.potential_V)
        read, ok = proton_buffer.stage_read(state, p, xp=np)
        after, valid = impl.imex_step(state, spec.execution.dt, control, p, xp=np)
        history = impl.STATE_TYPE(*(np.stack(v) for v in zip(state, after, strict=True)))
        impl.check_values(history, spec, steps=np.arange(2))  # Every ledger closes.
        for planted, reason in (
            (unread, "lack cells.binding.rapid_binding@1"),
            (formless, "declares no base forms"),
        ):
            for law, case in zip(planted, cases.values(), strict=True):
                with pytest.raises(ConfigError, match=reason):
                    parse_spec(world(dict(case.entry, law=law.law_id)))
        # FR-71: ion_rotary_step@1 declares base forms and reads cells.binding.rapid_binding@1,
        # so a turning population at a general closure's row is admitted, while unread or formless
        # planted copies stay refused by name.
        turning = world(cases["exchange"].entry)
        turning["model"]["transporters"] = {
            "populations": [rotary("rot_0", ion="K", k=1e-6)],
            "rotors": [shaft("s_0", "rot_0")],
        }
        parse_spec(turning)
        rot_unread = dataclasses.replace(
            ion_rotary_step.LAW, law_id="seamtest.cycle.rotary_unread@1", reads=()
        )
        rot_formless = dataclasses.replace(
            ion_rotary_step.LAW, law_id="seamtest.cycle.rotary_formless@1", forms=None
        )
        with law_registry.scope(laws.extended(rot_unread, rot_formless)):
            for planted_rot, reason in (
                (rot_unread, "lack cells.binding.rapid_binding@1"),
                (rot_formless, "declares no base forms"),
            ):
                bad = copy.deepcopy(turning)
                bad["model"]["transporters"]["populations"][0]["law"] = planted_rot.law_id
                with pytest.raises(ConfigError, match=reason):
                    parse_spec(bad)
    assert bool(ok) and bool(valid)
    m = transporter.probe(read, volts, control, p, xp=np).modes
    nodes = (*raw["model"]["cells"], *raw["model"]["extracellular"])
    stored = {
        s["id"]: tuple(n["initial_amount_fmol"][s["id"]] / n["volume_pL"] for n in nodes)
        for s in raw["model"]["species"]
    }
    free = stored | {s: (f, stored[s][1]) for s, (_, f, *_) in binders.items()}
    v = float(volts[0] - volts[1])
    for j, case in enumerate(cases.values()):
        x, at_totals = (float(reference(case.exact, *own(case, at, v))[2]) for at in (free, stored))
        assert float(m.x[0, j]) == pytest.approx(x, rel=0, abs=1e-11)  # The free ion's, as solved.
        assert abs(float(m.x[0, j]) - at_totals) > 0.4  # Planted: the stored totals'.
    volumes = [node["volume_pL"] for node in nodes]
    closed = {
        (s, 0): 1 / (f * volumes[0] * (1 + at * k_d / (f + k_d) ** 2))
        for s, (_, f, k_d, at) in binders.items()
    }
    through, left_out = (
        largest(
            row_sums(
                cases.values(), [own_rate(c, free, v, volumes, closed=d) for c in cases.values()]
            )
        )
        for d in (closed, None)
    )
    term = transporter.material_term(read, volts, control, p, xp=np)
    assert list(term) == pytest.approx(through, rel=1e-8, abs=0)
    assert left_out[0] > 10 * through[0]  # Planted: the closure's derivative left out.
    ids, cycles = list(spec.model.species_ids), np.asarray(after.cycle_count[0])
    assert np.all(cycles != 0)
    for s in binders:
        taken = math.fsum(
            n * float(c)
            for case, c in zip(cases.values(), cycles, strict=True)
            for row, n in zip(case.rows, case.nu, strict=True)
            if row == (s, "N")
        )
        assert float(after.amount_increment[ids.index(s), 0]) == pytest.approx(
            taken, rel=1e-12, abs=0
        )
