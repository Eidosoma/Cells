"""The ledgers of cells.model.assembly_lineages@2 (OL1, §3.3), each claim with planted errors (D187).

- The ledger closes at every saved row: F(n_t) − F(n_0) = W − Q, to rounding, under both probed
  token pairs, with held exchange, a lumen, regular mixing and catalysis (planted: the heat's sign
  flipped, the reservoir work dropped; each leaves a residual far beyond rounding).
- The ideal term is exact (ln n!) and its incremental change is its value's difference (planted:
  Stirling's form, which differs at small counts).
- The regular term's incremental state equals its exact recomputation after a run of events, and
  its change is its value's difference (planted: an asymmetric chi, which breaks the update).
- Every declared moiety is conserved at every row, held exchange counted from the reservoir's
  supply (planted: the supply ignored).
"""

import math

import numpy as np
import pytest

from cells.definitions.specs import parse_spec
from cells.models.assembly_lineages_v2 import (
    ideal_mixing,
    kernel,
    ledger,
    model,
    records,
    regular_mixing,
    runner,
)
from tests.assembly_lineage_v2_fixtures import definition, world

PAIRS = (("multinomial", "kept"), ("multinomial_less_one", "extinct"))


def run_of(measure, last, **kw):
    spec = parse_spec(definition(world(measure=measure, last=last), horizon=40.0, row_every=25,
                                 event_limit=3000, **kw))  # fmt: skip
    return spec, runner.run(spec)


@pytest.mark.parametrize("pair", PAIRS)
def test_the_ledger_closes_at_every_row_and_planted_bookings_do_not(pair):
    spec, run = run_of(*pair)
    rows = run.rows
    assert run.closure["holds"] and run.status in ("complete", "event_limit")
    assert len(rows["row_time"]) > 5 and np.max(np.abs(rows["reservoir_work_kT"])) > 1.0
    f, q, w = rows["free_energy_kT"], rows["event_heat_kT"], rows["reservoir_work_kT"]
    tolerance = ledger.closure_tolerance(np.abs(q).max() + np.abs(w).max(), 0.0, f, f[0])
    assert np.all(np.abs(ledger.residual(q, w, f, f[0])) <= tolerance)
    assert np.max(np.abs(ledger.residual(-q, w, f, f[0]))) > 1.0  # Planted: the heat's sign.
    assert np.max(np.abs(ledger.residual(q, 0 * w, f, f[0]))) > 1.0  # Planted: W dropped.


def host(spec):
    return model.structure(spec), model.layout(spec), model.tables(spec)


def test_the_ideal_term_is_exact_and_its_change_matches_its_value():
    spec = parse_spec(definition(world(regular=False, catalysis=False)))
    structure, layout, tables = host(spec)
    rng = np.random.default_rng(11)
    R = len(spec.model.world.steps)
    for _ in range(40):
        counts = np.zeros(structure.places, dtype=np.int64)
        for i, place in enumerate(spec.model.world.places):
            counts[i] = 0 if place.held else rng.integers(1, 9)
        totals = kernel.totals_of(counts, layout, np)
        for forward in (True, False):
            v = kernel.view(counts, totals, layout, structure.offset, forward, np)
            change = v.other - v.coeff  # The direction's move at its entries.
            delta = ideal_mixing.delta((), (), v, change, np)
            count_change, _ = runner.changes(layout, structure)
            for r in range(R):
                after = counts + count_change[r if forward else structure.steps + r]
                if np.any(after < 0):
                    continue
                exact = ideal_mixing.value(after, tables, ()) - ideal_mixing.value(
                    counts, tables, ()
                )
                assert delta[r] == pytest.approx(exact, abs=1e-11)
    # ln n! exactly: one membrane species' term at n molecules, against math.lgamma.
    n = np.zeros(structure.places, dtype=np.int64)
    i = spec.model.world.place_index("D@membrane")
    n[i] = 3
    mu = tables.mu0[i]
    assert ideal_mixing.value(n, tables, ()) == pytest.approx(
        3 * mu + math.lgamma(4) - math.lgamma(4), abs=1e-13
    )  # −ln N! + ln n_D! with N = n_D: they cancel.
    stirling = 3 * math.log(3) - 3  # Planted: Stirling's ln 3!, off by 0.8 k_BT at three.
    assert abs(stirling - math.lgamma(4)) > 0.5


def test_the_regular_term_is_exact_and_its_change_matches_its_value():
    spec = parse_spec(definition(world(catalysis=False), horizon=30.0, event_limit=200))
    structure, layout, tables = host(spec)
    (term_layout,) = layout.terms
    run = runner.run(spec)
    final = run.final
    y, s = final["term_states"][0]
    exact_y, exact_s = regular_mixing.state(final["counts"], final["totals"], term_layout, np)
    assert np.allclose(y, exact_y, rtol=0, atol=1e-10) and s == pytest.approx(exact_s, abs=1e-9)
    value = regular_mixing.value(final["counts"], tables, term_layout)
    N = final["totals"][kernel.MEMBRANE]
    assert value == pytest.approx(exact_s / (2 * N), abs=1e-12)
    # The change of each step equals the value's difference.
    counts = final["counts"].copy()
    totals = kernel.totals_of(counts, layout, np)
    state = regular_mixing.state(counts, totals, term_layout, np)
    v = kernel.view(counts, totals, layout, structure.offset, True, np)
    delta = regular_mixing.delta(state, term_layout, v, v.other - v.coeff, np)
    count_change, _ = runner.changes(layout, structure)
    for r in range(len(spec.model.world.steps)):
        after = counts + count_change[r]
        if np.all(after >= 0):
            exact = regular_mixing.value(after, tables, term_layout) - value
            assert delta[r] == pytest.approx(exact, abs=1e-11)
    # Planted: an asymmetric chi (A-B one way only) breaks the incremental update.
    (chi,) = term_layout
    skew = chi.copy()
    i, j = np.argwhere(chi != 0)[0]
    skew[i, j] += 0.5
    y0, s0 = regular_mixing.state(counts, totals, (skew,), np)
    places = np.asarray([j, i], dtype=np.int32)
    moved = np.asarray([1, 1], dtype=np.int64)
    y1, s1 = regular_mixing.update((y0, s0), (skew,), places, moved, np)
    after = counts.copy()
    after[[j, i]] += 1
    _, exact_s1 = regular_mixing.state(after, totals, (skew,), np)
    assert abs(s1 - exact_s1) > 0.1


def moieties(spec):
    """{moiety: [count per place]} of the world's places."""
    w = spec.model.world
    out = {}
    for i, place in enumerate(w.places):
        for moiety, count in w.species_by_id(place.species).moiety_counts().items():
            out.setdefault(moiety, np.zeros(len(w.places), dtype=np.int64))[i] += count
    return out


@pytest.mark.parametrize("pair", PAIRS)
def test_every_moiety_is_conserved_with_the_held_exchange_counted(pair):
    spec, run = run_of(*pair)
    rows = run.rows
    supplied = rows["reservoir_supplied"]
    assert supplied.any()  # The held precursor did exchange.
    for moiety, weights in moieties(spec).items():
        total = rows["place_count"] @ weights - supplied @ weights
        assert np.all(total == total[0]), moiety
    # Planted: the reservoir's supply ignored.
    weights = moieties(spec)["l"]
    assert not np.all(rows["place_count"] @ weights == (rows["place_count"] @ weights)[0])


# ---------------------------------------- FR-60: the work at a scheduled change of a state's energy
# Rows C1 and C2 of docs/STATE_ENERGY_WORK_DESIGN.md §7 (D430): one-carrier lanes of three worlds,
# R (the request's: d = 0, k tau = 10), T (finite time: d = 0, 4 k tau = 1) and U (an unequal pair:
# d = ln 2, relaxed), half the founders in each state, B raised by ln 3 at t1 and restored at t2;
# and C2, a frozen world. All run as lanes of one program (runner.run_lanes). The seeds are fixed
# here, before any run, and none is reused (the note's §12 lists the design's as spent): R 100,001
# to 100,512, U 200,001 to 200,512, T 300,001 to 301,536, C2 400,001 to 400,008, and the plants'
# 600,001 to 600,128, 700,001 to 700,128 and 800,001 to 800,128.
LN2, LN3 = math.log(2.0), math.log(3.0)
WORLDS = {
    "R": (0.0, 10.0, 10.0, 10.0, 512, 100_001),
    "U": (LN2, 10.0, 10.0, 10.0, 512, 200_001),
    "T": (0.0, 10.0, 0.25, 2.0, 1536, 300_001),
}  # d, t1, tau, tail, lanes, first seed
# Each world's pass bands at t1 and t2 (validation/assembly_lineages_v2/binomial_band.py at level
# 1e-5, the note's §6 table), and the fail bands (1e-9) a plant must land outside.
BANDS = {"R": ((206, 306), (86, 173)), "U": ((125, 219), (41, 110)), "T": ((682, 854), (444, 608))}
FAIL = {"R": ((187, 325), (72, 190)), "U": ((108, 237), (30, 125)), "T": ((649, 887), (414, 641))}
# The closed form (§7): p(B) at t1 and t2, from p_inf = 1/(1 + e^(d+u)) and the relaxation rate
# k(1 + e^(d+u)) at k = 1/s; R and U are relaxed by t1 and t2, T relaxes for 4 k tau = 1 only.
P_B = {"R": (0.5, 0.25), "U": (1 / 3, 1 / 7), "T": (0.5, 0.25 + 0.25 * math.exp(-1.0))}


def carrier_lanes(name, *, lanes=None, seed=None, diagnostic_lane=None):
    from tests.unit.test_assembly_lineages_v2_spec import carrier, change

    d, t1, tau, tail, count, first = WORLDS[name]
    out = []
    for i in range(lanes or count):
        w = carrier(d, founder=(1, 0) if i % 2 else (0, 1))
        defn = definition(w, horizon=t1 + tau + tail, event_limit=10**6, molecules=64, chunk=32,
                          row_every=10**6, seed=(seed or first) + i, trace=True,
                          observations=(t1, t1 + tau))  # fmt: skip
        defn["experiment"]["schedules"] = [change([{"B@pool": LN3}, {}], times=(t1, t1 + tau))]
        if diagnostic_lane == i:
            defn["experiment"]["diagnostic"] = True
        out.append(parse_spec(defn))
    return out


def frozen_lanes():
    """C2: A + E <-> B + E with the catalyst E absent, so both rates are exactly 0.0; three
    carriers in A and two in B, B raised by ln 3 at 1 s and restored at 2 s."""
    from tests.unit.test_assembly_lineages_v2_spec import carrier, change, species_v

    out = []
    for i in range(8):
        w = carrier(steps=[{"id": "flip", "phase": "pool", "reactants": {"A": 1, "E": 1},
                            "products": {"B": 1, "E": 1},
                            "law": "cells.reaction.stochastic_mass_action@1",
                            "forward_rate_per_s": 1.0}])  # fmt: skip
        w["species"].append(species_v("E", {"e": 1}, solution=0.0))
        w["phases"]["pool"]["species"].append({"id": "E", "kind": "finite"})
        w["founder"].update({"A@pool": 3, "B@pool": 2, "E@pool": 0})
        defn = definition(w, horizon=3.0, event_limit=10**6, molecules=64, chunk=32,
                          row_every=10**6, seed=400_001 + i, trace=True)  # fmt: skip
        defn["experiment"]["schedules"] = [change([{"B@pool": LN3}, {}], times=(1.0, 2.0))]
        out.append(parse_spec(defn))
    return out


def in_b_at(run, t):
    """B's count at t, replayed from the trace (the counts after every event at or before t)."""
    world = run.spec.model.world
    b, a = world.place_index("B@pool"), world.place_index("A@pool")
    count = int(run.rows["place_count"][0, b])
    for time, channel in zip(run.trace["event_time"], run.trace["event_channel"], strict=True):
        if time > t:
            break
        count += 1 if channel > 0 else -1  # flip: A -> B forward, B -> A reverse
    total = int(run.rows["place_count"][0, a]) + int(run.rows["place_count"][0, b])
    assert 0 <= count <= total  # every carrier is in A or B
    return count


def segment_twin(name, i):
    """The world declared at lane i's raised segment (B's potential raised by ln 3), parsed with the
    lane's own capacities: its pair-rule report is the segment's (the note's H2 and §4)."""
    from tests.unit.test_assembly_lineages_v2_spec import _raised, carrier

    d, t1, tau, tail, *_ = WORLDS[name]
    w = _raised(carrier(d, founder=(1, 0) if i % 2 else (0, 1)), {"B@pool": LN3})
    return parse_spec(definition(w, horizon=t1 + tau + tail, event_limit=10**6, molecules=64,
                                 chunk=32, row_every=10**6, trace=True))  # fmt: skip


def first_waits(run):
    """[(the first event's time after each change, its expected time)] of one lane: the draw at
    the change's next counter (the crossing draw discarded and counted, one per stop), its wait
    -ln(u1)/a0 from the change's time, a0 the held state's total rate in the new segment
    (kernel.event's convention). A segment with no event before the next stop has none."""
    from cells.models.assembly_lineages_v2 import potential_change as pc
    from cells.models.assembly_lineages_v2 import streams

    spec = run.spec
    world, structure = spec.model.world, model.structure(spec)
    schedule = pc.schedule_of(spec)
    times = run.trace["event_time"]
    rows = np.flatnonzero(run.rows["row_kind"] == runner.POTENTIAL)
    out = []
    for j, (t, row) in enumerate(zip(schedule.times, rows, strict=True), start=1):
        committed = int(np.searchsorted(times, t, side="right"))
        end = schedule.times[j] if j < len(schedule.times) else spec.experiment.time_horizon_s
        if committed == len(times) or times[committed] > end:
            continue  # this segment's draw crossed the next stop
        u1 = float(np.asarray(streams.uniforms(run.final["event_stream"], committed + j, 2))[0])
        layout = model.layout(spec, pc.external(world, structure.places, schedule.sets[j - 1]))
        counts = np.zeros(structure.places, dtype=np.int64)
        counts[: len(world.places)] = run.rows["place_count"][row]
        totals = kernel.totals_of(counts, layout, np)
        f, terms = kernel.states(counts, totals, layout, structure, np)
        total = float(np.cumsum(kernel.rates(counts, totals, f, terms, layout, structure, np))[-1])
        out.append((float(times[committed]), t + -np.log(u1) / total))
    return out


@pytest.fixture(scope="module")
def carrier_runs():
    """Every lane of R, U and T and C2's, in one call of one program (2,568 lanes)."""
    specs = {name: carrier_lanes(name, diagnostic_lane=0 if name == "R" else None)
             for name in WORLDS}  # fmt: skip
    specs["C2"] = frozen_lanes()
    flat = [s for name in (*WORLDS, "C2") for s in specs[name]]
    runs = runner.run_lanes(flat)
    out, k = {}, 0
    for name in (*WORLDS, "C2"):
        out[name] = runs[k : k + len(specs[name])]
        k += len(specs[name])
    return out


def test_a_potential_change_books_its_work_at_the_held_counts(carrier_runs, tmp_path):
    """C1: in every lane, both changes keep every count, the works are sum n du at the counts
    replayed from the trace to the declared time (bitwise), F after less F before is W, the books
    close, an observation at a change's time sees the state after it, and in R and T the net work
    is the heat. Over the lanes, the counts in B at t1 and t2 lie in their exact pass bands. One
    lane writes its bundle, with its diagnostic record, and reads it back."""
    from validation.assembly_lineages_v2 import binomial_band

    for name, runs in carrier_runs.items():
        if name == "C2":
            continue
        d, t1, tau, *_ = WORLDS[name]
        found = []
        for run in runs:
            run.check()
            first, second = run.potential["changes"]
            for record, t, (before, after) in ((first, t1, (0.0, LN3)),
                                               (second, t1 + tau, (LN3, 0.0))):  # fmt: skip
                n = in_b_at(run, t)
                assert record["time_s"] == t and record["counts"] == {"B@pool": n}
                expected = math.fsum([n * (after - before)]) + 0.0  # Σ n Δu, one place
                assert record["work_kT"] == expected  # equal bits
                assert abs(record["free_energy_after_kT"] - record["free_energy_before_kT"]
                           - record["work_kT"]) <= 1e-12  # fmt: skip
            found.append((first["counts"]["B@pool"], second["counts"]["B@pool"]))
            kinds, times = run.rows["row_kind"], run.rows["row_time"]
            observed = np.flatnonzero(kinds == runner.OBSERVED)
            changes = np.flatnonzero(kinds == runner.POTENTIAL)
            assert len(changes) == 2 and np.all(times[changes] == (t1, t1 + tau))
            for c, o in zip(changes, observed, strict=True):  # each observation after its change
                assert o == c + 1 and times[o] == times[c]
                assert np.array_equal(run.rows["place_count"][o], run.rows["place_count"][c])
                assert np.array_equal(run.rows["external_potential_kT"][o],
                                      run.rows["external_potential_kT"][c])  # fmt: skip
            assert run.rows["external_potential_kT"][changes[0]][1] == LN3
            work = run.rows["schedule_work_kT"][-1, 0]
            heat = run.rows["event_heat_kT"][-1]
            if d == 0.0:  # R and T: F(n; 0) is the same in A and B, so net work is the heat
                assert abs(work - heat) <= 1e-12
        for run in runs[:64]:  # the crossing draw discarded and counted, exactly, lane by lane
            for found_t, expected_t in first_waits(run):
                assert found_t == pytest.approx(expected_t, rel=1e-12, abs=0)
        lanes = len(runs)
        for k in range(2):  # the counts in B at each change, over the lanes
            count = sum(f[k] for f in found)
            assert binomial_band.band(lanes, P_B[name][k], 1e-5) == BANDS[name][k]
            assert binomial_band.band(lanes, P_B[name][k], 1e-9) == FAIL[name][k]
            lo, hi = BANDS[name][k]
            assert lo <= count <= hi, (name, k, count)
    from cells.models.assembly_lineages_v2 import balance

    lane = carrier_runs["R"][0]  # the pair rule at the raised set is the segment's own report
    assert lane.potential["check"][0]["world"] == balance.world_report(segment_twin("R", 0))
    # the diagnostic lane: its bundle, written and read back
    records.write_run(tmp_path / "R0", lane)
    _, run_json, arrays = records.read(tmp_path / "R0")
    assert run_json["potential_changes"]["payer"] == "source:potential_change/0"
    assert run_json["records"]["row_kind"]["legend"][str(runner.POTENTIAL)] == "potential_change"
    assert np.array_equal(arrays["schedule_work_kT"], lane.rows["schedule_work_kT"])
    assert (tmp_path / "R0" / "diagnostic.json").exists()


def test_the_schedule_check_reads_a_saved_run_s_changes_against_its_definition(
    carrier_runs, tmp_path
):
    """H4: validation/assembly_lineages_v2/potential_changes.py on a saved bundle: no finding for
    the run as written, and one for each control (the note's §7): one relabelled, both late, one
    extra at the end, one missing, two swapped."""
    import copy
    import json

    from validation.assembly_lineages_v2 import potential_changes

    records.write_run(tmp_path / "R1", carrier_runs["R"][1])
    assert potential_changes.check(tmp_path / "R1") == []
    definition = json.loads((tmp_path / "R1" / "resolved_config.json").read_text())
    saved = json.loads((tmp_path / "R1" / "run.json").read_text())

    def control(edit):
        record = copy.deepcopy(saved)
        edit(record["potential_changes"]["changes"])
        return potential_changes.findings(definition, record)

    controls = {
        "one relabelled": lambda c: c[0].update(kind="replacement"),
        "both late": lambda c: [r.update(time_s=r["time_s"] + 1e-9) for r in c],
        "one extra at the end": lambda c: c.append(dict(c[-1], change=len(c))),
        "one missing": lambda c: c.pop(),
        "two swapped": lambda c: c.reverse(),
    }  # fmt: skip
    for name, edit in controls.items():
        assert control(edit) != [], name


def test_a_frozen_world_s_two_changes_book_opposite_works_and_no_heat(carrier_runs):
    """C2: no event fires, the two works sum to 0.0 and Q is 0.0, in every lane."""
    for run in carrier_runs["C2"]:
        run.check()
        first, second = run.potential["changes"]
        assert first["work_kT"] == 2 * LN3 and second["work_kT"] == -2 * LN3
        assert first["work_kT"] + second["work_kT"] == 0.0
        assert len(run.trace["event_time"]) == 0 and run.rows["event_heat_kT"][-1] == 0.0
        assert run.rows["schedule_work_kT"][-1, 0] == 0.0


def test_the_potential_change_s_plants_are_caught(carrier_runs, monkeypatch):
    """C1's plants (the note's §7), each judged on its own check: the remainder (with a second
    fault in the heat), the wrong sign, the change on A, A lowered, only the work wrong (the
    ledger and the F check), stale rates, the change after the next event, the crossing draw
    kept (C1's first waits, in every lane, and T's band's power), and the pair rule's report
    keyed by the world alone (C1's check of the segment's report)."""
    from cells.models.assembly_lineages_v2 import potential_change as pc
    from validation.assembly_lineages_v2 import binomial_band

    runs = carrier_runs["R"]
    lane = next(r for r in runs if r.potential["changes"][0]["counts"]["B@pool"] == 1)
    rows = lane.rows
    f, q, w = rows["free_energy_kT"], rows["event_heat_kT"], rows["schedule_work_kT"][:, 0]
    tolerance = ledger.closure_tolerance(np.abs(q) + np.abs(w), 0.0, f, f[0])
    assert np.all(np.abs(ledger.residual(q, w, f, f[0])) <= tolerance)  # the honest books
    assert np.max(np.abs(ledger.residual(q, -w, f, f[0]))) >= 2 * LN3 - 1e-9  # the sign: 2 u n
    hot = 1.01 * q  # a second fault, in the heat: the honest work is refused, unchanged
    assert np.max(np.abs(ledger.residual(hot, w, f, f[0]))) > 1e-6
    remainder = (f - f[0]) + hot  # the remainder: it always closes, and its work moves
    assert np.all(np.abs(ledger.residual(hot, remainder, f, f[0])) <= 1e-9)
    assert np.max(np.abs(remainder - w)) > 1e-6
    # After the next event: the counts one event later than the declared time, in every lane
    # whose next event moves the carrier; C1's replayed counts see it.
    late = 0
    for run in runs:
        t1 = WORLDS["R"][1]
        times = run.trace["event_time"]
        k = int(np.searchsorted(times, t1, side="right"))
        if k < len(times) and times[k] < WORLDS["R"][1] + WORLDS["R"][2]:
            late += int(run.potential["changes"][0]["counts"]["B@pool"]
                        != in_b_at(run, float(times[k])))  # fmt: skip
    assert late > 100
    # The crossing draw kept: T at t2 would hold 0.479 in B, which lands outside its fail band
    # but with probability 7e-7 (the band's power, exact; the note's §6).
    lo, hi = FAIL["T"][1]
    assert 1.0 - binomial_band.outside(1536, 0.4789436409261814, lo, hi) < 1e-6
    # Engine plants, on 128 lanes of R with their own seeds (one program of 128 lanes).
    real_external, real_work = pc.external, pc.work

    def on_a(world, capacity, the_set):  # Planted: the change acts on A instead of B, throughout
        return real_external(world, capacity, tuple(("A@pool", u) for _, u in the_set))

    def work_on_a(world, counts, before, after):
        return real_work(world, counts, *(tuple(("A@pool", u) for _, u in s)
                                          for s in (before, after)))  # fmt: skip

    monkeypatch.setattr(pc, "external", on_a)
    monkeypatch.setattr(pc, "work", work_on_a)
    planted = runner.run_lanes(carrier_lanes("R", lanes=128, seed=600_001))
    count = sum(r.potential["changes"][1]["counts"]["B@pool"] for r in planted)
    lo, hi = binomial_band.band(128, 0.25, 1e-9)  # (6, 64): 128 lanes at 1/4
    assert not lo <= count <= hi  # caught: 3/4 in B at t2 (it escapes with probability 1e-9)
    monkeypatch.undo()

    def lowered_set(the_set):
        return tuple(("A@pool", -u) for _, u in the_set)

    def lowered(world, counts, before, after):  # Planted: A lowered by u, not B raised: the same
        return real_work(world, counts, lowered_set(before), lowered_set(after))  # trajectory

    monkeypatch.setattr(pc, "external", lambda w_, c_, s_: real_external(w_, c_, lowered_set(s_)))
    monkeypatch.setattr(pc, "work", lowered)
    planted = runner.run_lanes(carrier_lanes("R", lanes=128, seed=700_001))
    assert all(r.closure["holds"] for r in planted)  # the books close on it
    wrong = sum(int(r.potential["changes"][0]["work_kT"] != math.fsum([in_b_at(r, 10.0) * LN3])
                    + 0.0) for r in planted)  # fmt: skip
    assert wrong == len(planted)  # caught in every lane by C1's per-lane work
    monkeypatch.undo()

    def founders_counts(world, counts, before, after):  # Planted: the founder's counts
        return real_work(world, np.asarray([1, 0, 1][: len(counts)]), before, after)

    monkeypatch.setattr(pc, "work", founders_counts)
    planted = runner.run_lanes(carrier_lanes("R", lanes=128, seed=700_001))
    assert any(not r.closure["holds"] for r in planted)  # caught by the ledger
    assert any(
        abs(c["free_energy_after_kT"] - c["free_energy_before_kT"] - c["work_kT"]) > 1e-12
        for r in planted
        for c in r.potential["changes"]
    )  # and by C1's F check
    monkeypatch.undo()
    shear = runner._shear

    def kept(specs, host_layouts, holders, plans, lanes, layout, due, initial, device):
        """Planted: the crossing draw kept, its counter not counted, so the next wait reuses it."""
        import jax

        lanes, layout = shear(specs, host_layouts, holders, plans, lanes, layout, due, initial,
                              device)  # fmt: skip
        host = jax.tree_util.tree_map(np.array, lanes)
        host.age[list(due)] -= 1
        return jax.device_put(host, device), layout

    monkeypatch.setattr(runner, "_shear", kept)
    planted = runner.run_lanes(carrier_lanes("R", lanes=128, seed=700_001))
    pairs = [pair for r in planted for pair in first_waits(r)]
    assert pairs and all(found != pytest.approx(expected, rel=1e-12, abs=0)
                         for found, expected in pairs)  # caught in every lane  # fmt: skip
    monkeypatch.undo()
    from cells.models.assembly_lineages_v2 import balance
    from tests.unit.test_assembly_lineages_v2_spec import report_key_world_only

    monkeypatch.setattr(balance, "_WORLD_REPORTS", {})  # Planted: the report keyed by the world
    monkeypatch.setattr(balance, "world_report", report_key_world_only)
    planted = runner.run_lanes(carrier_lanes("R", lanes=128, seed=700_001))
    served = planted[0].potential["check"][0]["world"]
    assert served != balance.world_report(segment_twin("R", 0))  # caught: the start's report
    monkeypatch.undo()
    monkeypatch.setattr(runner, "_renewed", lambda changed, remade: changed)  # Planted: stale
    planted = runner.run_lanes(carrier_lanes("R", lanes=128, seed=700_001))
    refused = [r for r in planted if not r.closure["holds"]]
    assert refused and all(r.closure["max_abs_residual_kT"] >= LN3 - 1e-9 for r in refused)


def test_each_lane_keeps_its_own_limits_through_a_change(monkeypatch):
    """A segment's arrays are shared by the lanes of one world and set; each lane keeps its own lane
    values through a change (its base key, horizon and event limit; runner._lane_segment). Of 128
    lanes of R, half of each world's lanes stop at 15 events, most of them after t1: each ends
    event_limit at its own count, and the others run to the horizon. Planted: the shared arrays'
    own limit for every lane, under which a lane ends at another lane's limit."""
    import dataclasses

    def lanes():
        specs = carrier_lanes("R", lanes=128, seed=800_001)
        return [dataclasses.replace(s, experiment=dataclasses.replace(s.experiment,
                                                                      event_limit=15))
                if i % 4 in (1, 2) else s for i, s in enumerate(specs)]  # fmt: skip

    runs = runner.run_lanes(lanes())
    limited = [r for i, r in enumerate(runs) if i % 4 in (1, 2)]
    assert all(r.status == "event_limit" and r.timings["events"] == 15 for r in limited)
    assert sum(len(r.potential["changes"]) > 0 for r in limited) > 32  # reached after t1
    assert all(r.status == "complete" for i, r in enumerate(runs) if i % 4 in (0, 3))
    real = runner._lane_segment
    monkeypatch.setattr(runner, "_lane_segment",
                        lambda segment, own: real(segment, own)._replace(
                            event_limit=segment.event_limit))  # fmt: skip
    planted = runner.run_lanes(lanes())
    moved = [i for i, (p, r) in enumerate(zip(planted, runs, strict=True))
             if (p.status, p.timings["events"]) != (r.status, r.timings["events"])]  # fmt: skip
    assert moved  # caught: a lane ends at another lane's limit
