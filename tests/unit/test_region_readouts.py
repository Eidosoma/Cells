"""FR-33's region export and passive tracer (validation/regions), run on the FR-7 lane's example
world with its transferred species also cleared and made in the cell
(validation/regions/example.py).

Two compiled worlds: the example's, 500 steps of 1 ms shared by the first two rows, and the
reviewer's two-node diffusion, 100 steps of 0.01 s, for the third. Their cost and reason (D224): two
compiles, about a minute on the timed lane. They keep the region export's quantities and the
tracer's cohorts working against their identities and closed forms, and keep the tracer refusing a
two-way movement its net records cannot see.

The tracer's error at the mixing node is its trapezoid split's, second order in dt, and set by the
inflow within a step relative to the node's amount (validation/regions/readouts.py, "Its limit").
The bounds below hold the measured errors with a margin. Without inflow its split is exact.

Host-only rows (the review of 21 November 2026; the example's world parsed, no run, synthetic
records from closed forms; about 1 s together, beside the module's imports) keep the tracer
refusing what it cannot do:
- finding 1, a step it cannot resolve (r = O/S above 0.01 where the node gains material or sends
  it along a route);
- finding 4, a law it neither reads nor lists as shown inert (the wash), with the registry walked so
  that a new law is refused until it is classified;
- finding 7, its own cohort names as a caller's;
- and, for D260's follow-up, a long draining run admitted at its records' rounding (about 1 s);
- D265's findings 2, 4 and 5: equivalent spellings of a time name one step, a drain followed by
  turnover is refused beside the long drain, and a region naming a node twice is refused.

Each is planted where its refusal is lifted: the returned rows' invariant (each cohort non-negative,
the cohorts summing to the node's amount) catches the negative split and the vanished cohort.

FR-66's rows (cells.assays: regional_amounts, fluorescence and bright_amounts;
docs/FLUORESCENCE_READER_DESIGN.md §7 and §11, D430). They compile nothing. Their cost and reason
(D224): about 0.5 s together, beside the module's imports (pytest's durations, CPU 2, 28 November).
- Rows A to E, I and J, the refusals and the plants are arithmetic on FR-66's table.
- Rows F and H each parse and bind a first-test world once (about 0.2 s each with the engine
  imported), with no run, and save the composite's host observer's columns for two synthetic states.
  H's world labels P_U before P, so that P's shares are the second labelled species'.
- Row G reads the region export of the module's own run (the `out` fixture).
- Rows H, I and J are the independent acceptance's three findings (28 November).

They keep the reader's identities (the weighted sums, the conversion, the bright selection against
FR-33's label_nodes) holding exactly, and keep it refusing what FR-66 refuses. Each identity check
is one function. Every plant breaks the reader's own code at a seam the test patches, and must fail
a check that the honest code passes (D430: a plant shows that each check can fail). The refusals are
checked by their messages.
"""

import copy
import dataclasses
import json
import math
import re
from types import SimpleNamespace

import numpy as np
import pytest

from cells.assays import bright_amounts as bright
from cells.assays import fluorescence
from cells.assays import regional_amounts as regional
from cells.definitions import pump_composite_spec as composite_spec
from cells.definitions.specs import parse_spec
from cells.operators.contract import Operator
from cells.registry.models import get_model
from validation.compartment_transfer import example as base
from validation.regions import example, readouts


@pytest.fixture(scope="module")
def run():
    return example.run()


@pytest.fixture(scope="module")
def out(run):
    return example.exports(run)


def _close(a, b, scale):
    return abs(a - b) <= 1e-12 * scale + 1e-18


def test_the_region_export_keeps_its_identities(run, out):
    st, sd = out["ST"], out["SD"]
    for rows in (st, sd):
        assert len(rows["times"]) >= 10
        for inside, outside, whole in zip(rows["inside_fmol"], rows["outside_fmol"],
                                          rows["whole_cell_fmol"], strict=True):  # fmt: skip
            assert _close(inside + outside, whole, whole)
    # ST over [ecs_0]: the region's decrease is the release, and the cell's loss and production,
    # outside the region, change the whole cell.
    a0 = st["inside_fmol"][0]
    for k in range(len(st["times"])):
        assert _close(a0 - st["inside_fmol"][k], st["transfer_fmol"]["release"][k], a0)
        assert st["loss_fmol"][base.NODE_T][k] == 0.0
        net = st["loss_fmol"][base.CELL][k] - st["produced_fmol"][base.CELL][k]
        assert _close(st["whole_cell_fmol"][0] - st["whole_cell_fmol"][k], net, a0)
    assert st["transfer_fmol"]["release"][-1] > 0.3 * a0 and st["loss_fmol"][base.CELL][-1] > 0
    # SD over [ecs_1], local destruction: the region's decrease is its loss, and nothing moves.
    d0 = sd["inside_fmol"][0]
    assert sd["transfer_fmol"] == {}
    for k in range(len(sd["times"])):
        lost = sd["loss_fmol"][base.NODE_D][k]
        assert _close(d0 - sd["inside_fmol"][k], lost, d0)
        assert _close(sd["whole_cell_fmol"][0] - sd["whole_cell_fmol"][k], lost, d0)
    # A region of two nodes, the cell and ecs_1: the release flows into it.
    spec, times, states = run
    two = readouts.region_rows(spec, times, states, base.ST, [base.CELL, base.NODE_D],
                               samples=st["times"])  # fmt: skip
    for k in range(len(two["times"])):
        assert _close(two["inside_fmol"][k], st["outside_fmol"][k], a0)
        gain = (two["transfer_fmol"]["release"][k] + two["produced_fmol"][base.CELL][k]
                - two["loss_fmol"][base.CELL][k])  # fmt: skip
        assert _close(two["inside_fmol"][k] - two["inside_fmol"][0], gain, a0)
    # A region outside one cell's nodes is refused.
    with pytest.raises(ValueError, match="not the nodes of one cell"):
        readouts.region_rows(spec, times, states, base.ST, [base.NODE_T, "bath"])


def test_the_tracer_names_the_cohort_that_lost_material(run, out, monkeypatch):
    traced, closed, st = out["trace"], out["closed"], out["ST"]
    amount, loss, moved = traced["amount"], traced["loss"], traced["transfer"]
    a0 = amount["from_ecs_0"][base.NODE_T][0]
    # Every node's cohorts sum to the engine's amount there; the cell is the mixing node.
    for k, t in enumerate(traced["times"]):
        if t in st["times"]:
            row = st["times"].index(t)
            for node in (base.CELL, base.NODE_T, base.NODE_D):
                held = sum(amount[c][node][k] for c in amount)
                assert _close(held, st["node_fmol"][node][row], a0)
    # At the mixing node each cohort and its cumulative loss meet the closed forms: the received
    # one, the cell's own, and the made material, labelled pulse, then chase.
    for name, key, bound in (("from_ecs_0", "A", 1e-6), ("in_cell", "B", 5e-6),
                             ("pulse", "pulse", 5e-6), ("chase", "chase", 5e-6)):  # fmt: skip
        scale = max(closed[f"{key}_cell"])
        got, lost = amount[name][base.CELL], loss[name][base.CELL]
        assert max(abs(g - c) for g, c in zip(got, closed[f"{key}_cell"], strict=True)) <= (
            bound * scale
        ), name
        assert max(abs(g - c) for g, c in zip(lost, closed[f"{key}_lost"], strict=True)) <= (
            bound * scale
        ), name
    # The cell's loss is named by cohort: the shares sum to turnover's record there.
    total = sum(loss[c][base.CELL][-1] for c in loss)
    assert math.isclose(total, st["loss_fmol"][base.CELL][-1], rel_tol=1e-12)
    assert loss["unlabelled"][base.CELL][-1] == 0.0 and amount["chase"][base.CELL][0] == 0.0
    # The release carries the donor's one cohort.
    assert math.isclose(moved["from_ecs_0"]["release"][-1], st["transfer_fmol"]["release"][-1],
                        rel_tol=1e-12)  # fmt: skip
    assert moved["in_cell"]["release"][-1] == 0.0
    # Without inflow the split is exact: two cohorts at the donor keep their fractions.
    spec, times, states = run
    split = readouts.trace(spec, times, states, base.ST,
                           {"p30": {base.NODE_T: 0.3}, "p70": {base.NODE_T: 0.7}})  # fmt: skip
    p30, p70 = (np.array(split["amount"][c][base.NODE_T]) for c in ("p30", "p70"))
    assert np.max(np.abs(p30 / (p30 + p70) - 0.3)) <= 1e-14
    # A mover the tracer does not read breaks the closure, and the trace is refused.
    whole = readouts.world_map
    monkeypatch.setattr(readouts, "world_map", lambda s, x: dict(whole(s, x), routes=[]))
    with pytest.raises(ValueError, match="do not close"):
        readouts.trace(spec, times, states, base.ST, example.COHORTS)


def test_a_two_way_movement_the_net_records_cannot_see_is_refused():
    """The reviewer's case (validation/regions/example.py): equal totals exchanging by diffusion."""
    spec = parse_spec(example.two_node_diffusion())
    times, states = readouts.runs(spec)
    with pytest.raises(ValueError, match="face face_lr diffuses it"):
        readouts.trace(spec, times, states, "S", {"label": {"left": 0.9, "right": 0.1}})
    # The explicit label row carries the label through the face's own law: 0.3 fmol on the right.
    _, layout = get_model(spec.model).initial_values(spec)
    labelled = readouts.world_map(spec, "L")
    right = labelled["nodes"].index("right")
    assert abs(times[-1] - 1.0) < 1e-12
    amount = readouts.node_records(spec, layout, states[-1], labelled)[0][right]
    assert abs(amount - 0.3) <= 1e-5
    total = readouts.node_records(spec, layout, states[-1], readouts.world_map(spec, "S"))[0]
    assert abs(total[right] - 1.0) <= 1e-12  # S's own totals never move.


# ------------------------------------------------------------------ the review of 21 November 2026
# Host only: the example's world parsed (no run), with synthetic records built from closed forms.


def _synthetic(times, cell, *, produced=None, cleared=None, ecs_1=None, donor=None, moved=None):
    """(spec, states) of the example's world with ST's cell amount cell(t) fmol, its cumulative
    production and clearance there, ecs_1's amount (its declared one by default), ecs_0's amount
    donor(t) and the release's cumulative move moved(t) into the cell (none by default), and
    every other record constant."""
    spec = parse_spec(example.world())
    state0, layout = get_model(spec.model).initial_values(spec)
    wmap = readouts.world_map(spec, base.ST)
    row = wmap["row"]
    c, d = wmap["cells"].index(base.CELL), wmap["outside"].index(base.NODE_D)
    e = wmap["outside"].index(base.NODE_T)
    (release,) = wmap["routes"]
    ref_c = np.asarray(layout.amount_reference)[row, c]
    ref_d = np.asarray(layout.extracellular_amount_reference)[row, d]
    ref_e = np.asarray(layout.extracellular_amount_reference)[row, e]
    states = []
    for t in times:
        amounts = np.zeros_like(np.asarray(state0.amount_increment))
        outside = np.zeros_like(np.asarray(state0.extracellular_amount_increment))
        amounts[row, c] = cell(t) - ref_c
        if ecs_1 is not None:
            outside[row, d] = ecs_1 - ref_d
        if donor is not None:
            outside[row, e] = donor(t) - ref_e
        exchange = np.zeros(len(np.asarray(state0.exchange_moved_fmol)))
        exchange[release["index"]] = 0.0 if moved is None else release["sign"] * moved(t)
        made, gone = np.zeros_like(amounts), np.zeros_like(amounts)
        made[row, c] = 0.0 if produced is None else produced(t)
        gone[row, c] = 0.0 if cleared is None else cleared(t)
        states.append(SimpleNamespace(
            amount_increment=amounts, extracellular_amount_increment=outside,
            turnover_produced_fmol=made, turnover_cleared_fmol=gone, exchange_moved_fmol=exchange,
        ))  # fmt: skip
    return spec, states


def test_the_tracer_refuses_a_step_it_cannot_resolve(monkeypatch):
    """Finding 1 (P1; host only, about 1 s). The cell's pool at 1 fmol, made at 4 fmol/s and
    cleared at 4/s, so it stays at 1 fmol:
    - one 1 s step has r = O/S = 2 at a node that gains material, so it is refused (the update would
      give its starting cohort -1/3 for e^-4 = 0.018316);
    - planted, the bound off: the returned rows' invariant refuses the negative cohort;
    - at 400 steps of 2.5 ms (r = 0.005) the starting cohort is e^-4 within the stated 4.3e-4 of
      it, the made one 1 - e^-4, and resolution_largest is 0.005;
    - with no gains a node is exact at any r: the cell cleared at 1/s, one 1 s step (r = 0.46),
      two cohorts keep 30 and 70% of its amount e^-1;
    - a node that sends material along a route is held to the bound too, since its arrivals shape
      its receiver's split: a donor at r = 0.76 into the cell at r = 0.01 is refused;
    - a node empty at both ends of every step (ecs_1 at 0 fmol) holds no cohort, with no NaN."""
    pool = {"cell": dict(cell=lambda t: 1.0, produced=lambda t: 4 * t, cleared=lambda t: 4 * t)}
    spec, states = _synthetic([0.0, 1.0], **pool["cell"])
    own = {"own": {base.CELL: 1.0}}
    with pytest.raises(ValueError, match="r = O/S = 2 .*above the tracer's resolution 0.01"):
        readouts.trace(spec, [0.0, 1.0], states, base.ST, own)
    monkeypatch.setattr(readouts, "RESOLUTION", np.inf)
    with pytest.raises(ValueError, match="cell_0, t = 1.0, are not non-negative"):
        readouts.trace(spec, [0.0, 1.0], states, base.ST, own)
    monkeypatch.undo()
    times = [k * 0.0025 for k in range(401)]
    spec, states = _synthetic(times, ecs_1=0.0, **pool["cell"])
    traced = readouts.trace(spec, times, states, base.ST, own)
    old, made = traced["amount"]["own"][base.CELL][-1], traced["amount"]["produced"][base.CELL][-1]
    assert abs(old - math.exp(-4)) <= 4.3e-4 * math.exp(-4)
    assert abs(made - (1 - math.exp(-4))) <= 4.3e-4 * math.exp(-4)
    assert traced["resolution_largest"] == pytest.approx(0.005, rel=1e-12)
    assert traced["resolution_bound"] == 0.01
    assert all(v == 0.0 for c in traced["amount"] for v in traced["amount"][c][base.NODE_D])
    spec, states = _synthetic(
        [0.0, 1.0], cell=lambda t: math.exp(-t), cleared=lambda t: 1 - math.exp(-t)
    )
    split = readouts.trace(spec, [0.0, 1.0], states, base.ST,
                           {"p30": {base.CELL: 0.3}, "p70": {base.CELL: 0.7}})  # fmt: skip
    p30, p70 = (split["amount"][c][base.CELL][-1] for c in ("p30", "p70"))
    assert p30 == pytest.approx(0.3 * math.exp(-1), rel=1e-15)
    assert p70 == pytest.approx(0.7 * math.exp(-1), rel=1e-15)
    assert split["resolution_largest"] == 0.0  # No node gained or sent material.
    # A donor draining most of itself in one step (kappa dt = 2) into the cell, which gains it at
    # r = 0.01: refused at the donor, whose own split is exact but whose arrivals would put 9.4e-4
    # of the cell's amount on the wrong cohort (the advisor's case).
    kappa, k = 2.0, 0.0183

    def fed(t):
        return math.exp(-k * t) + kappa / (k - kappa) * (math.exp(-kappa * t) - math.exp(-k * t))

    spec, states = _synthetic(
        [0.0, 1.0],
        fed,
        cleared=lambda t: 1.0 + (1.0 - math.exp(-kappa * t)) - fed(t),
        donor=lambda t: math.exp(-kappa * t),
        moved=lambda t: 1.0 - math.exp(-kappa * t),
    )
    with pytest.raises(ValueError, match="out of ecs_0, which gains material in it or sends it"):
        readouts.trace(spec, [0.0, 1.0], states, base.ST, {"own": {base.CELL: 1.0}})


def test_every_law_the_tools_do_not_read_is_refused():
    """Finding 4 (P2; host only, about 1 s). Fail closed: the tracer and the export refuse every
    operator law they neither read nor list as shown inert, and every declared kind.
    - FR-27's well without its sites, washed at 1 s, on the router (the retired wash's world
      re-declared through the takeover, D437): both refuse the router by name (it moves every free
      species at its nodes, and declares no species, so a check for a species field missed the
      wash: the tracer kept all 60 fmol of the label while the wash took 30);
    - a law in no list is refused, and so is a kind, and a charged species (its channel, pump and
      membrane fluxes are in-step laws neither tool reads);
    - every registered law is classified, and each one listed as shown inert writes no species
      amount, provides no amount view, replaces none at an event and closes no node."""
    from validation.liquid_routing import takeover
    from validation.tissue import wash_schedule_fixtures as wash

    washed = [(1.0, "well", 0.5, {wash.TRACER: 60.0 / wash.V_WELL})]
    raw = takeover.router_side(wash.with_wash(wash.well(sites=False, end=2.0), ["well"], washed))
    spec = parse_spec(raw)
    message = "cells.operator.liquid_routing@1 routes its nodes' liquid to records and between"
    with pytest.raises(ValueError, match=message):
        readouts.trace(spec, [0.0], [None], wash.TRACER, {"label": {"well": 1.0}})
    with pytest.raises(ValueError, match=message):
        readouts.region_rows(spec, [0.0], [None], wash.TRACER, ["specimen"])
    ion = parse_spec(example.world())
    charged = ion.model.species_ids[ion.model.valence.index(1)]
    with pytest.raises(ValueError, match="it is charged"):
        readouts.trace(ion, [0.0], [None], charged, {"label": {base.CELL: 1.0}})
    model = SimpleNamespace(species_ids=("S",), valence=(0,), faces=(), junctions=(), membranes=(),
                            operators=(SimpleNamespace(law="unclassified_law@1"),),
                            kinds=(("a_kind", None),))  # fmt: skip
    with pytest.raises(ValueError, match="unclassified_law@1 is not classified here.*kind a_kind"):
        readouts.check_movers(SimpleNamespace(model=model), "S", readouts.TRACER_READS)
    from cells.operators import OPERATORS

    reads = set(readouts.EXPORT_READS) | set(readouts.TRACER_READS)
    listed = [reads, set(readouts.SHOWN_INERT), set(readouts.REFUSED) - reads]
    assert sorted(set(OPERATORS) - set().union(*listed)) == [], "classify the new law here"
    assert not (set(readouts.SHOWN_INERT) & (set(readouts.REFUSED) | reads))
    amounts = {"amount_increment", "extracellular_amount_increment", "amount_reference",
               "extracellular_amount_reference"}  # fmt: skip
    masks = {"active", "outside_active", "membrane_active", "face_active", "junction_active"}
    for law in readouts.SHOWN_INERT:
        op = OPERATORS[law]
        written = set(op.ENTITY_WRITES) | set(op.REPLACES) | set(op.EVENT_REPLACES)
        assert not written & amounts, law
        assert not set(op.VIEW_FIELDS) & (amounts | masks), law
        assert not set(op.CLOSES) & (amounts | masks), law


def test_the_tracers_own_cohort_names_are_refused(monkeypatch):
    """Finding 7 (P2; host only, about 1 s): a caller's cohort named unlabelled or produced is
    refused (the tracer's own column replaced it on export, and a 1 fmol pool exported 0 fmol at
    t = 0); so are an unknown node and a fraction outside [0, 1]. Planted, the names admitted: the
    returned rows' invariant refuses the vanished cohort."""
    spec, states = _synthetic([0.0, 1.0], cell=lambda t: 1.0)
    for name in ("unlabelled", "produced"):
        with pytest.raises(ValueError, match=f"cohort '{name}' is the tracer's own name"):
            readouts.trace(spec, [0.0, 1.0], states, base.ST, {name: {base.CELL: 1.0}})
    with pytest.raises(ValueError, match="unknown node 'nowhere'"):
        readouts.trace(spec, [0.0, 1.0], states, base.ST, {"c": {"nowhere": 1.0}})
    with pytest.raises(ValueError, match="lies outside \\[0, 1\\]"):
        readouts.trace(spec, [0.0, 1.0], states, base.ST, {"c": {base.CELL: -0.5}})
    monkeypatch.setattr(readouts, "RESERVED", ())
    with pytest.raises(ValueError, match="cell_0, t = 0.0, sum to 0.0 fmol, not the node's 1.0"):
        readouts.trace(spec, [0.0, 1.0], states, base.ST, {"unlabelled": {base.CELL: 1.0}})


def test_a_long_draining_run_closes_at_its_records_rounding(monkeypatch):
    """The closure's tolerance follows the terms actually summed (D260's follow-up; host only,
    about 1 s): each node's stored reference and increment, and each cumulative record, at both
    ends of the step.
    - A long draining run is admitted: the cell cleared at 1/s from its declared amount for 40 s
      in 2000 steps, to e^-40 of it, far below its reference's rounding. Its two cohorts keep 30
      and 70%.
    - Planted, with those sizes left out (records_rounding): the closure refuses it, as it did
      before (a false refusal, for the records' own rounding).
    - The reviewer's f1, the steady pool in one 1 s step, is still refused, by the resolution."""
    times = [k * 0.02 for k in range(2001)]
    spec, _ = _synthetic([0.0], cell=lambda t: 0.0)
    _, layout = get_model(spec.model).initial_values(spec)
    wmap = readouts.world_map(spec, base.ST)
    n0 = float(np.asarray(layout.amount_reference)[wmap["row"], 0])
    spec, states = _synthetic(
        times, cell=lambda t: n0 * math.exp(-t), cleared=lambda t: n0 * (1 - math.exp(-t))
    )
    cohorts = {"p30": {base.CELL: 0.3}, "p70": {base.CELL: 0.7}}
    traced = readouts.trace(spec, times, states, base.ST, cohorts)
    p30, p70 = (np.asarray(traced["amount"][c][base.CELL]) for c in ("p30", "p70"))
    assert np.max(np.abs(p30 / (p30 + p70) - 0.3)) <= 1e-12
    assert p30[-1] + p70[-1] == pytest.approx(n0 * math.exp(-40), rel=1e-6)
    monkeypatch.setattr(readouts, "records_rounding", lambda *args: 0.0)
    with pytest.raises(ValueError, match="do not close"):
        readouts.trace(spec, times, states, base.ST, cohorts)
    monkeypatch.undo()
    pool = dict(cell=lambda t: 1.0, produced=lambda t: 4 * t, cleared=lambda t: 4 * t)
    spec, states = _synthetic([0.0, 1.0], **pool)
    with pytest.raises(ValueError, match="r = O/S = 2 .*above the tracer's resolution 0.01"):
        readouts.trace(spec, [0.0, 1.0], states, base.ST, {"own": {base.CELL: 1.0}})
    # D265 finding 4, beside the long drain: 1 fmol drained to 2^-47 in 1 s, then made and cleared
    # at four times that pool. The cumulative clearance's rounding exceeds the second step's pool,
    # so the resolution test and the cohort bound read the step's own terms: refused at r = 2 (on
    # main the old cohort was -33% with both checks at 0). Planted, the bound off: the rows'
    # invariant refuses the negative cohort.
    x = 2.0**-47
    spec, states = _synthetic(
        [0.0, 1.0, 2.0],
        cell=lambda t: 1.0 if t == 0 else x,
        produced=lambda t: 4 * x if t == 2 else 0.0,
        cleared=lambda t: {0.0: 0.0, 1.0: 1 - x}.get(t, 1 - x + 4 * x),
    )
    old = {"old": {base.CELL: 1.0}}
    with pytest.raises(ValueError, match="t = 2.0 s .*r = O/S = 2 "):
        readouts.trace(spec, [0.0, 1.0, 2.0], states, base.ST, old)
    monkeypatch.setattr(readouts, "RESOLUTION", np.inf)
    with pytest.raises(ValueError, match="cell_0, t = 2.0, are not non-negative"):
        readouts.trace(spec, [0.0, 1.0, 2.0], states, base.ST, old)


def test_equivalent_spellings_of_a_time_name_one_step(monkeypatch):
    """D265 finding 2 (P1; host only, about 1 s). A label switch or a sample at 0.3 and at
    0.1 + 0.2 name the same step: one resolver (step_index) gives the index both tools use. On
    main the second spelling put none of the step's production into the new cohort and the export
    returned no row. A time no step matches, or that two match, is refused, and so are two samples
    or two switches naming one step. Planted, the resolver made exact: the second spelling is
    refused, never silently given another step."""
    times = [0.0, 0.1, 0.2, 0.3, 0.4]
    spec, states = _synthetic(times, cell=lambda t: 1.0, produced=lambda t: 1e-3 * t,
                              cleared=lambda t: 1e-3 * t)  # fmt: skip
    own = {"own": {base.CELL: 1.0}}
    made, rows = [], []
    for at in (0.3, 0.1 + 0.2):
        traced = readouts.trace(spec, times, states, base.ST, own, produced=[(0.0, "a"), (at, "b")])
        made.append(traced["amount"]["b"][base.CELL])
        rows.append(readouts.region_rows(spec, times, states, base.ST, [base.NODE_T], samples=[at]))
    assert made[0] == made[1] and made[0][-1] > 0
    assert rows[0] == rows[1] and rows[0]["times"] == [0.3]
    for bad, message in (([0.35], "not an accepted step's time"), ([0.3, 0.1 + 0.2], "same step")):
        with pytest.raises(ValueError, match=message):
            readouts.region_rows(spec, times, states, base.ST, [base.NODE_T], samples=bad)
    with pytest.raises(ValueError, match="label switch to 'b' at 0.35 s is not an accepted"):
        readouts.trace(spec, times, states, base.ST, own, produced=[(0.35, "b")])
    with pytest.raises(ValueError, match="two label switches name the same step"):
        readouts.trace(spec, times, states, base.ST, own, produced=[(0.3, "a"), (0.1 + 0.2, "b")])
    close = [0.0, 0.3, 0.3 + 1e-13, 0.4]
    spec2, states2 = _synthetic(close, cell=lambda t: 1.0)
    with pytest.raises(ValueError, match="ambiguous: 2 steps"):
        readouts.region_rows(spec2, close, states2, base.ST, [base.NODE_T], samples=[0.3])
    monkeypatch.setattr(readouts, "TIME_RTOL", 0.0)
    with pytest.raises(ValueError, match="0.30000000000000004 s is not an accepted step's time"):
        readouts.trace(spec, times, states, base.ST, own, produced=[(0.1 + 0.2, "b")])


def test_a_region_naming_a_node_twice_is_refused(monkeypatch):
    """D265 finding 5 (P2; host only, about 1 s). On main, ecs_0 named twice returned 0.002 fmol
    inside and -0.000999 outside a cell holding 0.001001001 fmol. A repeated node is refused,
    from one list or from overlapping ones. Planted, the repetition admitted: every row's bounds
    (0 <= inside <= whole cell, so outside >= 0) refuse it."""
    spec, states = _synthetic([0.0], cell=lambda t: 1e-6)
    for region in ([base.NODE_T, base.NODE_T], [base.CELL] + [base.CELL, base.NODE_D]):
        with pytest.raises(ValueError, match="names a node twice"):
            readouts.region_rows(spec, [0.0], states, base.ST, region)
    monkeypatch.setattr(readouts, "_distinct", lambda region: None)
    with pytest.raises(ValueError, match="outside -0.000998999.* below 0"):
        readouts.region_rows(spec, [0.0], states, base.ST, [base.NODE_T, base.NODE_T])


# ------------------------------------------------------------------ FR-66: a fluorescence reader
# Host only (module docstring). FR-66's table as a light-off trajectory: row 0 is the request's
# later state and row 1 moves 0.25 fmol from region 2 to region 1. The region IDs' sorted order
# swaps regions 2 and 3, so a keyed export read in its dictionary's order reads them swapped.

IDS = ("soma", "spine_b", "spine_a")
TIMES = (0.0, 60.0)  # s
LATER = ((0.25, 1.50, 0.75), (0.50, 1.25, 0.75))  # fmol, [row, region]
PREBLEACH = (1.0, 2.0, 1.0)  # fmol
MASKS = {"whole": (1.0, 1.0, 1.0), "tilted": (1.0, 0.5, 0.0)}
# Each mask's (signals [row], prebleach signal, ratios [row]): 2.5 / 4 and 1 / 2, then 1.125 / 2.
TABLE = {"whole": ((2.5, 2.5), 4.0, (0.625, 0.625)), "tilted": ((1.0, 1.125), 2.0, (0.5, 0.5625))}
VOLUMES = ((0.5, 4.0, 2.0), (1.0, 5.0, 0.5))  # pL, each row's own: none is 1 pL.
PRE_VOLUMES = (0.5, 4.0, 2.0)  # pL
U = 2.0**-53


def _reads(reading, expected):
    """Each mask's signals, prebleach signal and ratios, exactly."""
    for mask, (signals, prebleach, ratios) in expected.items():
        got = reading["masks"][mask]
        assert got["weighted_bright_fmol"] == signals, (mask, got)
        assert got["weighted_prebleach_fmol"] == prebleach, (mask, got)
        assert got["ratio"] == ratios, (mask, got)


def _sorted_json(value):
    """value written as JSON with sorted keys and read back: lists keep their order, and
    dictionaries take their keys' sorted order."""
    return json.loads(json.dumps(value, sort_keys=True))


def check_acceptance():
    """Row A: FR-66's table through [1, 1, 1] and [1, 0.5, 0], exactly, from arrays and from
    keyed exports read back from sorted JSON, with the prebleach state keyed too, or not."""
    masks = fluorescence.CollectionMasks(IDS, MASKS)
    before = regional.RegionalState(IDS, PREBLEACH, "FR-66's prebleach row")
    later = regional.RegionalAmounts(IDS, TIMES, LATER, "FR-66's table")
    _reads(masks.read(later, prebleach=before), TABLE)
    rows = {i: [row[k] for row in LATER] for k, i in enumerate(IDS)}
    export = _sorted_json(dict(nodes=IDS, times=TIMES, node_fmol=rows))
    assert list(export["node_fmol"]) == sorted(IDS) != list(IDS)
    keyed = regional.RegionalAmounts.from_export(
        export["nodes"], export["times"], export["node_fmol"], "FR-66's table, keyed"
    )
    state = _sorted_json(dict(nodes=IDS, node_fmol=dict(zip(IDS, PREBLEACH, strict=True))))
    keyed_before = regional.RegionalState.from_export(state["nodes"], state["node_fmol"], "keyed")
    _reads(masks.read(keyed, prebleach=keyed_before), TABLE)
    _reads(masks.read(keyed, prebleach=before), TABLE)


def check_invariance():
    """Row B: half the prebleach everywhere reads 0.5 through both masks; region 2 split at its
    weight (0.25 + 1.25 fmol, prebleach 0.5 + 1.5) reads row 0's signals, prebleach and ratios
    exactly, and a split that is not dyadic (0.1 + 1.4, prebleach 0.3 + 1.7) within 5 u."""
    masks = fluorescence.CollectionMasks(IDS, MASKS)
    before = regional.RegionalState(IDS, PREBLEACH, "prebleach")
    half = regional.RegionalAmounts(IDS, (0.0,), [[0.5 * p for p in PREBLEACH]], "half of it")
    dimmed = {"whole": ((2.0,), 4.0, (0.5,)), "tilted": ((1.0,), 2.0, (0.5,))}
    _reads(masks.read(half, prebleach=before), dimmed)
    split_ids = ("soma", "spine_b1", "spine_b2", "spine_a")
    split_masks = fluorescence.CollectionMasks(
        split_ids, {"whole": (1.0, 1.0, 1.0, 1.0), "tilted": (1.0, 0.5, 0.5, 0.0)}
    )
    row_0 = {mask: ((s[0],), p, (r[0],)) for mask, (s, p, r) in TABLE.items()}
    for parts, pre_parts in (((0.25, 1.25), (0.5, 1.5)), ((0.1, 1.4), (0.3, 1.7))):
        split = regional.RegionalAmounts(split_ids, (0.0,), [[0.25, *parts, 0.75]], "split")
        split_before = regional.RegionalState(split_ids, (1.0, *pre_parts, 1.0), "split")
        reading = split_masks.read(split, prebleach=split_before)
        if parts == (0.25, 1.25):
            _reads(reading, row_0)
            continue
        for mask, ((signal,), pre, (ratio,)) in row_0.items():
            got = reading["masks"][mask]
            assert abs(got["weighted_bright_fmol"][0] / signal - 1) <= 5 * U, (mask, got)
            assert abs(got["weighted_prebleach_fmol"] / pre - 1) <= 5 * U, (mask, got)
            assert abs(got["ratio"][0] / ratio - 1) <= 5 * U, (mask, got)


def check_concentrations():
    """Row C: concentrations at each row's own volumes, [0.5, 4, 2] pL then [1, 5, 0.5], and the
    prebleach state's at [0.5, 4, 2], give A's amounts and readings exactly."""
    conc = np.array(LATER) / np.array(VOLUMES)
    pre_conc = np.array(PREBLEACH) / np.array(PRE_VOLUMES)
    later = regional.RegionalAmounts.from_concentrations(
        IDS, TIMES, conc, np.array(VOLUMES), "FR-66's table in mM"
    )
    before = regional.RegionalState.from_concentrations(
        IDS, pre_conc, np.array(PRE_VOLUMES), "its prebleach row in mM"
    )
    assert later.amounts_fmol.tolist() == [list(row) for row in LATER]
    assert before.amounts_fmol.tolist() == list(PREBLEACH)
    _reads(fluorescence.CollectionMasks(IDS, MASKS).read(later, prebleach=before), TABLE)


def check_unchanged():
    """Row E: every input array's bytes are the same after two reads through both masks, from
    arrays and from concentrations; the two readings are equal; and a value keeps a read-only
    copy, which a later write by the caller does not reach."""
    inputs = dict(
        later=np.array(LATER),
        before=np.array(PREBLEACH),
        conc=np.array(LATER) / np.array(VOLUMES),
        volumes=np.array(VOLUMES),
        pre_conc=np.array(PREBLEACH) / np.array(PRE_VOLUMES),
        pre_volumes=np.array(PRE_VOLUMES),
    )
    kept = {name: value.tobytes() for name, value in inputs.items()}
    masks, readings = fluorescence.CollectionMasks(IDS, MASKS), []
    for _ in range(2):
        a = regional.RegionalAmounts(IDS, TIMES, inputs["later"], "fmol")
        b = regional.RegionalState(IDS, inputs["before"], "fmol")
        c = regional.RegionalAmounts.from_concentrations(
            IDS, TIMES, inputs["conc"], inputs["volumes"], "mM"
        )
        d = regional.RegionalState.from_concentrations(
            IDS, inputs["pre_conc"], inputs["pre_volumes"], "mM"
        )
        readings.append((masks.read(a, prebleach=b), masks.read(c, prebleach=d)))
    assert {name: value.tobytes() for name, value in inputs.items()} == kept
    assert readings[0] == readings[1]
    assert not any(v.flags.writeable for v in (a.times_s, a.amounts_fmol, d.amounts_fmol))
    inputs["later"][0, 0] = 9.0
    assert a.amounts_fmol[0, 0] == LATER[0][0]


def _two_rows(raw, folder, others=None):
    """A first-test world parsed and bound, with no run: its initial state and a state with 0.2 fmol
    of P moved from the donor to the receiver, P's shares (0.7, 0.3) at the donor and (0.25, 0.75)
    at the receiver, and another labelled species' {species: (the donor's, the receiver's)}. The
    composite's host observer forms both rows' columns, which are saved under write_run's names in
    `folder` and read back as a run's would be: (spec, states, times, path)."""
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, layout = model.initial_values(spec)
    outside = [o.id for o in spec.model.extracellular]
    (owner,) = [d for d in spec.model.operators if d.law == example.LABELS_LAW]
    labelled = [s.id for s in owner.species]
    row = list(spec.model.species_ids).index("P")
    amounts = np.array(state.extracellular_amount_increment)
    amounts[row, outside.index("donor")] -= 0.2
    amounts[row, outside.index("receiver")] += 0.2
    shares = np.array(state.label_outside_share)
    for species, (donor, receiver) in {"P": ((0.7, 0.3), (0.25, 0.75)), **(others or {})}.items():
        shares[labelled.index(species), :, outside.index("donor")] = donor
        shares[labelled.index(species), :, outside.index("receiver")] = receiver
    moved = state._replace(extracellular_amount_increment=amounts, label_outside_share=shares)
    times = np.array([0.0, spec.execution.dt])
    history = type(state)(*(np.stack([np.asarray(a), np.asarray(b)])
                            for a, b in zip(state, moved, strict=True)))  # fmt: skip
    observed = model.observe_history(times, history, layout, times, spec)
    path = folder / "trajectory.npz"
    np.savez(path, **{"observation_times" if k == "times" else f"observed_{k}": v
                      for k, v in vars(observed).items()})  # fmt: skip
    return spec, [state, moved], times.tolist(), path


@pytest.fixture(scope="module")
def first_test(tmp_path_factory):
    """FR-33's first-test world, with P its one labelled species (_two_rows)."""
    return _two_rows(example.first_test_world("transfer"), tmp_path_factory.mktemp("fr66"))


@pytest.fixture(scope="module")
def two_labelled(tmp_path_factory):
    """FR-33's first-test world with P_U labelled too, before P, with P's own labels and initial
    shares, so that P is the second labelled species; P_U's shares are (0.1, 0.9) at the donor and
    (0.6, 0.4) at the receiver (_two_rows)."""
    raw = example.first_test_world("transfer")
    (owner,) = [o for o in raw["model"]["operators"] if o["law"] == example.LABELS_LAW]
    (entry,) = copy.deepcopy(owner["species"])
    owner["species"].insert(0, dict(entry, id="P_U"))
    others = {"P_U": ((0.1, 0.9), (0.6, 0.4))}
    return _two_rows(raw, tmp_path_factory.mktemp("fr66_two"), others)


def check_bright(first_test):
    """Row F: bright amounts from the saved columns against FR-33's label_nodes, bit for bit.
    - Each label at each node, a node to a region: its product itself.
    - Both labels over the donor and the receiver, and one label over both: math.fsum of
      label_nodes' values over those nodes and labels.
    - The source names the base label (the first test's `donor`) only when it is selected."""
    spec, states, times, path = first_test
    nodes = ("cell_0", "donor", "receiver")
    labels = {k: readouts.label_nodes(spec, times, states, "P", k) for k in ("donor", "receiver")}
    pair = ("donor", "receiver")
    with np.load(path) as columns:
        for label, theirs in labels.items():
            ours = bright.bright_amounts(spec, columns, "P", [label], [(n, [n]) for n in nodes])
            assert ours.region_ids == nodes and ours.times_s.tolist() == times
            for k, node in enumerate(nodes):
                want = np.array(theirs["node_fmol"][node])
                assert ours.amounts_fmol[:, k].tobytes() == want.tobytes(), (label, node)
        both = bright.bright_amounts(spec, columns, "P", list(labels), [("pair", pair)])
        one = bright.bright_amounts(spec, columns, "P", ["receiver"], [("pair", pair)])
    for k in range(len(times)):
        assert both.amounts_fmol[k, 0] == math.fsum(
            labels[label]["node_fmol"][node][k] for label in labels for node in pair
        )
        assert one.amounts_fmol[k, 0] == math.fsum(
            labels["receiver"]["node_fmol"][node][k] for node in pair
        )
    assert "the base label 'donor'" in both.source and "base label" not in one.source


def check_real_export(run, out):
    """Row G: FR-33's region export of ST on the module's own run, read by key through three masks
    against its first row, named as a reference row.
    - Every signal is math.fsum of the export's own node rows, exactly, and each ratio is the
      signal over the first row's.
    - [0, 1, 0] reads its inside amount exactly, and [1, 1, 1] its whole cell's within rounding.
    - The export and every state are unchanged."""
    st, (_, _, states) = out["ST"], run
    kept, state_bytes = copy.deepcopy(st), [np.asarray(v).tobytes() for s in states for v in s]
    nodes = st["cell_nodes"]
    amounts = regional.RegionalAmounts.from_export(
        nodes, st["times"], st["node_fmol"], "FR-33's region export of ST over its cell's nodes"
    )
    masks = fluorescence.CollectionMasks(
        nodes, {"tilted": (1.0, 0.5, 0.0), "region": (0.0, 1.0, 0.0), "whole": (1.0, 1.0, 1.0)}
    )
    reading = masks.read(amounts, prebleach=amounts.state(st["times"][0]))
    assert reading["prebleach_kind"] == "reference row"
    assert reading["prebleach_row_s"] == st["times"][0]
    for mask, fractions in masks.fractions.items():
        want = tuple(
            math.fsum(w * st["node_fmol"][n][k] for w, n in zip(fractions, nodes, strict=True))
            for k in range(len(st["times"]))
        )
        got = reading["masks"][mask]
        assert got["weighted_bright_fmol"] == want, mask
        assert got["weighted_prebleach_fmol"] == want[0], mask
        assert got["ratio"] == tuple(s / want[0] for s in want), mask
    assert reading["masks"]["region"]["weighted_bright_fmol"] == tuple(st["inside_fmol"])
    for signal, whole in zip(reading["masks"]["whole"]["weighted_bright_fmol"],
                             st["whole_cell_fmol"], strict=True):  # fmt: skip
        assert _close(signal, whole, whole)
    assert st == kept
    assert [np.asarray(v).tobytes() for s in states for v in s] == state_bytes


def check_second_labelled(two_labelled):
    """Row H (the acceptance's finding 1): with P_U labelled before P, P's bright amounts from the
    saved columns equal label_nodes, bit for bit, at each label and node. Row F's world labels P
    alone, where reading the first labelled species' shares is right by chance; here P_U's shares
    differ from P's at the donor and the receiver."""
    spec, states, times, path = two_labelled
    (owner,) = [d for d in spec.model.operators if d.law == example.LABELS_LAW]
    assert [s.id for s in owner.species] == ["P_U", "P"]
    nodes, differing = ("cell_0", "donor", "receiver"), []
    with np.load(path) as columns:
        for label in ("donor", "receiver"):
            ours = bright.bright_amounts(spec, columns, "P", [label], [(n, [n]) for n in nodes])
            theirs = readouts.label_nodes(spec, times, states, "P", label)
            for k, node in enumerate(nodes):
                got, want = ours.amounts_fmol[:, k], np.array(theirs["node_fmol"][node])
                if got.tobytes() != want.tobytes():
                    differing.append((label, node, got.tolist(), want.tolist()))
    assert differing == [], differing


def _refusal(call):
    """The message of the ValueError that call raises; AssertionError where it raises none."""
    try:
        call()
    except ValueError as refusal:
        return str(refusal)
    raise AssertionError("not refused")


def check_reference_mark():
    """Row I (finding 2): the reference-row mark, a claim about where the numbers came from, is set
    only by state(t). The constructor refuses it by name, given by keyword or by position, and so
    does dataclasses.replace of a reference row with other numbers. The row reads as a reference
    row, and a state made from its own numbers as a supplied one."""
    later = regional.RegionalAmounts(IDS, TIMES, LATER, "table")
    row = later.state(60.0)
    named = "reference_row_s (60.0) is set only by RegionalAmounts.state(t)"
    for call in (
        lambda: regional.RegionalState(IDS, PREBLEACH, "measured", reference_row_s=60.0),
        lambda: regional.RegionalState(IDS, PREBLEACH, "measured", 60.0),
        lambda: dataclasses.replace(row, amounts_fmol=PREBLEACH),
    ):
        assert named in _refusal(call)
    masks = fluorescence.CollectionMasks(IDS, MASKS)
    assert masks.read(later, prebleach=row)["prebleach_kind"] == "reference row"
    copied = regional.RegionalState(IDS, row.amounts_fmol, row.source)
    assert masks.read(later, prebleach=copied)["prebleach_kind"] == "supplied state"


def check_finite():
    """Row J (finding 3): a reading that is not finite is refused, never recorded. The refusal names
    each such mask and what of it is not finite.
    - A subnormal prebleach (5e-324 fmol at the receiver) passes the default floor of 0, and its
      ratio is inf: refused, naming the receiver's mask and not the whole one beside it.
    - Signals whose sum exceeds the float range (two regions at 1e308 fmol): the signal and the
      ratio named.
    - A prebleach signal beyond the float range: named.
    - A large finite ratio, 7.5e299, is read."""
    masks = fluorescence.CollectionMasks(IDS, {"receiver": (0.0, 0.0, 1.0), "whole": (1.0,) * 3})
    later = regional.RegionalAmounts(IDS, TIMES, LATER, "table")
    tiny = regional.RegionalState(IDS, (1.0, 2.0, 5e-324), "a subnormal at the receiver")
    message = _refusal(lambda: masks.read(later, prebleach=tiny))
    assert "for 'receiver': its ratio is inf at 2 of 2 rows, the first at t = 0.0 s." in message
    assert "'whole'" not in message
    huge = regional.RegionalAmounts(IDS, (0.0,), [[1e308, 1e308, 0.0]], "beyond the range")
    before = regional.RegionalState(IDS, PREBLEACH, "prebleach")
    message = _refusal(lambda: masks.read(huge, prebleach=before))
    signal = "its signal is inf at 1 of 1 rows, the first at t = 0.0 s"
    assert f"for 'whole': {signal}, its ratio is inf at 1 of 1 rows" in message
    beyond = regional.RegionalState(IDS, (1e308, 1e308, 1.0), "beyond the range")
    message = _refusal(lambda: masks.read(later, prebleach=beyond))
    assert "for 'whole': its prebleach signal is inf fmol." in message
    assert "'receiver'" not in message
    small = regional.RegionalState(IDS, (1.0, 2.0, 1e-300), "small")
    assert masks.read(later, prebleach=small)["masks"]["receiver"]["ratio"] == (7.5e299, 7.5e299)


CHECKS = {
    "acceptance": lambda request: check_acceptance(),
    "invariance": lambda request: check_invariance(),
    "concentrations": lambda request: check_concentrations(),
    "unchanged": lambda request: check_unchanged(),
    "bright": lambda request: check_bright(request.getfixturevalue("first_test")),
    "real_export": lambda request: check_real_export(
        request.getfixturevalue("run"), request.getfixturevalue("out")
    ),
    "second_labelled": lambda request: check_second_labelled(
        request.getfixturevalue("two_labelled")
    ),
    "reference_mark": lambda request: check_reference_mark(),
    "finite": lambda request: check_finite(),
}


# The plants (D430): each replaces one seam of the reader's own code with a wrong form.
def _squared(fractions, amounts):
    return math.fsum(w * w * float(a) for w, a in zip(fractions, amounts, strict=True))


def _normalised(fractions, amounts):
    return math.fsum(w * float(a) for w, a in zip(fractions, amounts, strict=True)) / sum(fractions)


def _unweighted_prebleach(fractions, rows, prebleach):
    pre = math.fsum(float(p) for p in prebleach)
    signals = tuple(fluorescence._weighted(fractions, row) for row in rows)
    return signals, pre, tuple(s / pre for s in signals)


def _mean_of_regional_ratios(fractions, rows, prebleach):
    signals = tuple(fluorescence._weighted(fractions, row) for row in rows)
    kept = [(k, w) for k, w in enumerate(fractions) if w > 0]
    total = math.fsum(w for _, w in kept)
    ratios = tuple(math.fsum(w * row[k] / prebleach[k] for k, w in kept) / total for row in rows)
    return signals, fluorescence._weighted(fractions, prebleach), ratios


def _prebleach_from_row_0(fractions, rows, prebleach):
    pre = fluorescence._weighted(fractions, rows[0])
    signals = tuple(fluorescence._weighted(fractions, row) for row in rows)
    return signals, pre, tuple(s / pre for s in signals)


def _dictionary_order(ids, mapping, what):
    return list(mapping.values())


def _twice(c, v):
    return c * v * v


def _twice_amounts_only(c, v):
    return c * v * v if c.ndim == 2 else c * v


def _never(c, v):
    return c.copy()


def _row_0_volumes(c, v):
    return c * v[:1] if c.ndim == 2 else c * v


def _in_place(c, v):
    return np.multiply(c, v, out=c)


_LABEL_LISTS = bright._label_lists


def _labels_reversed(owner, spec, declaration):
    labelled, lists, width = _LABEL_LISTS(owner, spec, declaration)
    return labelled, {s: list(reversed(labels)) for s, labels in lists.items()}, width


def _total_times_mean_share(amounts, shares):
    return amounts.sum(axis=1) * shares.mean(axis=1)


def _first_labelled(share, labelled, species):
    return share[:, 0]


def _mark_admitted(row):
    return None


def _finite_assumed(times, signals, prebleach, ratios):
    return []


# name: (module, seam, its replacement, the checks it must fail); every check meets at least one.
PLANTS = {
    "weights_squared": (fluorescence, "_weighted", _squared,
                        ("acceptance", "invariance", "real_export")),
    "weights_normalised": (fluorescence, "_weighted", _normalised,
                           ("acceptance", "invariance", "real_export")),
    "prebleach_unweighted": (fluorescence, "_mask_reading", _unweighted_prebleach,
                             ("acceptance", "invariance")),
    "mean_of_regional_ratios": (fluorescence, "_mask_reading", _mean_of_regional_ratios,
                                ("acceptance", "invariance")),
    "prebleach_from_row_0": (fluorescence, "_mask_reading", _prebleach_from_row_0,
                             ("acceptance", "invariance")),
    "dictionary_order": (regional, "_by_id", _dictionary_order, ("acceptance",)),
    "converted_twice": (regional, "_fmol", _twice, ("concentrations",)),
    "converted_twice_amounts_only": (regional, "_fmol", _twice_amounts_only, ("concentrations",)),
    "never_converted": (regional, "_fmol", _never, ("concentrations",)),
    "row_0_volumes_at_every_row": (regional, "_fmol", _row_0_volumes, ("concentrations",)),
    "converted_in_place": (regional, "_fmol", _in_place, ("unchanged",)),
    "labels_reversed": (bright, "_label_lists", _labels_reversed, ("bright",)),
    "total_times_mean_share": (bright, "_region_bright", _total_times_mean_share, ("bright",)),
    "first_labelled_index": (bright, "_species_shares", _first_labelled, ("second_labelled",)),
    "mark_settable": (regional, "_refuse_mark", _mark_admitted, ("reference_mark",)),
    "non_finite_recorded": (fluorescence, "_non_finite", _finite_assumed, ("finite",)),
}  # fmt: skip
PAIRS = [(plant, check) for plant, (*_, checks) in PLANTS.items() for check in checks]


@pytest.mark.parametrize("check", CHECKS)
def test_fr66_each_identity_check_passes(check, request):
    """Rows A, B, C, E, F, G, H, I and J on the honest code (their checks' docstrings)."""
    CHECKS[check](request)


@pytest.mark.parametrize(("plant", "check"), PAIRS, ids=[f"{p}-{c}" for p, c in PAIRS])
def test_fr66_each_plant_fails_its_check(plant, check, request, monkeypatch):
    """D430: with one seam of the reader replaced by a wrong form, a check the honest code passes
    fails (the note's §7 plants; the dimming check and [1, 1, 1] alone are blind to most)."""
    module, seam, replacement, _ = PLANTS[plant]
    monkeypatch.setattr(module, seam, replacement)
    with pytest.raises(AssertionError):
        CHECKS[check](request)


def test_fr66_every_check_meets_a_plant():
    assert set().union(*(checks for *_, checks in PLANTS.values())) == set(CHECKS)




FRACTION = "Mask 'm': the fraction at region 'spine_b' is a finite real number in \\[0, 1\\], not "


def test_fr66_the_refusals_name_what_they_refuse():
    """Row D: the note's §5 refusals, each by its message: region orders that differ, invalid
    fractions and masks, region IDs, values, keyed exports, concentrations and rows; an input of the
    wrong type, and a missing prebleach state."""
    masks = fluorescence.CollectionMasks(IDS, MASKS)
    later = regional.RegionalAmounts(IDS, TIMES, LATER, "table")
    before = regional.RegionalState(IDS, PREBLEACH, "prebleach")
    swapped = (IDS[0], IDS[2], IDS[1])
    order = "at index 1: 'spine_a', where the amounts have 'spine_b' \\(the same regions in another"
    with pytest.raises(ValueError, match=f"The masks' region IDs differ from the amounts' {order}"):
        fluorescence.CollectionMasks(swapped, MASKS).read(later, prebleach=before)
    with pytest.raises(ValueError, match=f"The prebleach state's region IDs differ .* {order}"):
        masks.read(later, prebleach=regional.RegionalState(swapped, PREBLEACH, "prebleach"))
    with pytest.raises(ValueError, match="at index 2: None, where the amounts have 'spine_a'\\."):
        fluorescence.CollectionMasks(IDS[:2], {"m": (1, 1)}).read(later, prebleach=before)
    for bad in (1.5, -0.1, math.nan, math.inf, True, np.True_, "0.5", None):
        with pytest.raises(ValueError, match=FRACTION + re.escape(repr(bad))):
            fluorescence.CollectionMasks(IDS, {"m": (1.0, bad, 0.0)})
    for fractions, message in (
        ({"m": (1.0, 0.5)}, "Mask 'm' gives 2 fractions for 3 regions"),
        ({" ": (1.0, 1.0, 1.0)}, "A mask ID is a nonblank string"),
        ({}, "with at least one mask"),
        ({"m": "110"}, "Mask 'm' is a sequence of fractions"),
    ):
        with pytest.raises(ValueError, match=message):
            fluorescence.CollectionMasks(IDS, fractions)
    for ids, message in (
        (("soma", "soma", "x"), "name a region more than once: \\['soma'\\]"),
        (("soma", "", "x"), "a region ID is a nonblank string, not ''"),
        ((), "name no region"),
        ("soma", "are a sequence of region IDs"),
    ):
        with pytest.raises(ValueError, match=message):
            fluorescence.CollectionMasks(ids, {"m": (1.0,) * len(ids)})
        with pytest.raises(ValueError, match=message):
            regional.RegionalState(ids, (1.0,) * len(ids), "s")
    with pytest.raises(ValueError, match="reads RegionalAmounts .* not tuple"):
        masks.read(LATER, prebleach=before)
    with pytest.raises(ValueError, match="The prebleach state is a RegionalState .* not ndarray"):
        masks.read(later, prebleach=np.array(PREBLEACH))
    with pytest.raises(TypeError, match="prebleach"):
        masks.read(later)
    for amounts, message in (
        ([[0.25, -1.0, 0.75]] * 2, "finite and at least 0 fmol"),
        ([[0.25, math.nan, 0.75]] * 2, "finite and at least 0 fmol"),
        (LATER[0], "have the shape \\(3,\\), not \\(2, 3\\)"),
        ([["a", "b", "c"]] * 2, "are real numbers, not <U1 values"),
    ):
        with pytest.raises(ValueError, match=message):
            regional.RegionalAmounts(IDS, TIMES, amounts, "s")
    for times in ((60.0, 0.0), (0.0, 0.0), (0.0, math.nan)):
        with pytest.raises(ValueError, match="times are finite and strictly increasing"):
            regional.RegionalAmounts(IDS, times, LATER, "s")
    with pytest.raises(ValueError, match="The amounts' source is a nonblank string"):
        regional.RegionalAmounts(IDS, TIMES, LATER, " ")
    with pytest.raises(ValueError, match="The state's source is a nonblank string"):
        regional.RegionalState(IDS, PREBLEACH, None)
    rows = {"soma": [0.25, 0.5], "spine_b": [1.5, 1.25], "spine_c": [0.75, 0.75]}
    with pytest.raises(ValueError, match="missing \\['spine_a'\\], extra \\['spine_c'\\]"):
        regional.RegionalAmounts.from_export(IDS, TIMES, rows, "s")
    short = {"soma": [0.25], "spine_b": [1.5, 1.25], "spine_a": [0.75, 0.75]}
    with pytest.raises(ValueError, match="amounts of 'soma' are one per time, 2, not \\(1,\\)"):
        regional.RegionalAmounts.from_export(IDS, TIMES, short, "s")
    series = {i: [row[k] for row in LATER] for k, i in enumerate(IDS)}
    with pytest.raises(ValueError, match="have the shape \\(3, 2\\), not \\(3,\\)"):
        regional.RegionalState.from_export(IDS, series, "s")
    conc = np.array(LATER) / np.array(VOLUMES)
    for volumes, message in (
        (np.array(PRE_VOLUMES), "differ in shape: each concentration is converted"),
        (np.zeros((2, 3)), "volumes are finite and positive"),
        (np.full((2, 3), math.inf), "volumes are finite and positive"),
    ):
        with pytest.raises(ValueError, match=message):
            regional.RegionalAmounts.from_concentrations(IDS, TIMES, conc, volumes, "s")
    with pytest.raises(ValueError, match="concentrations are finite and at least 0 mM"):
        regional.RegionalState.from_concentrations(IDS, (-1.0, 0.5, 0.5), PRE_VOLUMES, "s")
    with pytest.raises(ValueError, match="No row of the amounts is at t = 30.0 s"):
        later.state(30.0)
    with pytest.raises(ValueError, match="A row's time is a finite real number of s"):
        later.state("0")
    close = regional.RegionalAmounts(IDS, (1.0, math.nextafter(1.0, 2.0)), LATER, "s")
    with pytest.raises(ValueError, match="Rows \\[0, 1\\] of the amounts are all at the instant"):
        close.state(1.0)
    tenths = regional.RegionalAmounts(IDS, (0.3, 60.0), LATER, "s")
    assert tenths.state(0.1 + 0.2).amounts_fmol.tolist() == list(LATER[0])  # One instant.


def test_fr66_a_low_prebleach_refuses_the_call_naming_every_such_mask():
    """D430 Q3 (b) and Q5 (a): a mask whose prebleach signal is at or below the declared floor (0 by
    default) refuses the whole call, before any row is read, and the refusal names every such mask.
    - Two all-zero masks beside a good one: one refusal naming both, not the good one.
    - At the floor (the tilted mask's 2.0 fmol) refused; at the next float below it, read.
    - An empty region's trace (FR-33's first test starts its receiver at 1e-9 fmol): read by default
      at 7.5e8, refused under a declared floor of 1e-6 fmol.
    - A floor that is negative, not finite or not a number is refused."""
    later = regional.RegionalAmounts(IDS, TIMES, LATER, "table")
    before = regional.RegionalState(IDS, PREBLEACH, "prebleach")
    zeros = {"dark": (0.0, 0.0, 0.0), "whole": (1.0, 1.0, 1.0), "also_dark": (0.0, 0.0, 0.0)}
    named = "for 'dark' \\(0.0 fmol\\), 'also_dark' \\(0.0 fmol\\)\\. The call is refused"
    with pytest.raises(ValueError, match=named) as refusal:
        fluorescence.CollectionMasks(IDS, zeros).read(later, prebleach=before)
    assert "'whole'" not in str(refusal.value)
    masks = fluorescence.CollectionMasks(IDS, MASKS)
    with pytest.raises(ValueError, match="the floor of 2.0 fmol for 'tilted' \\(2.0 fmol\\)\\."):
        masks.read(later, prebleach=before, floor_fmol=2.0)
    below = math.nextafter(2.0, 0.0)
    reading = masks.read(later, prebleach=before, floor_fmol=below)
    assert reading["prebleach_floor_fmol"] == below
    _reads(reading, TABLE)
    receiver = fluorescence.CollectionMasks(IDS, {"receiver": (0.0, 0.0, 1.0)})
    trace = regional.RegionalState(IDS, (1.0, 2.0, 1e-9), "a receiver at a trace")
    assert receiver.read(later, prebleach=trace)["masks"]["receiver"]["ratio"] == (7.5e8, 7.5e8)
    with pytest.raises(ValueError, match="for 'receiver' \\(1e-09 fmol\\)"):
        receiver.read(later, prebleach=trace, floor_fmol=1e-6)
    for floor in (-1.0, math.nan, math.inf, True, "0"):
        with pytest.raises(ValueError, match="The prebleach floor is a finite number of fmol"):
            masks.read(later, prebleach=before, floor_fmol=floor)


def test_fr66_the_record_states_its_inputs_and_a_reference_row():
    """The record (D430 Q4 (a)): region IDs, times, both sources, the floor, what is not modelled
    and each mask's fractions, as plain floats, strings and tuples. A row named by state(t) is a
    reference row, from the state's own mark, whichever run it came from. A state made from the
    same numbers is a supplied one, even though its source says it is a row. A ratio above 1 is
    read."""
    masks = fluorescence.CollectionMasks(IDS, MASKS)
    later = regional.RegionalAmounts(IDS, TIMES, LATER, "FR-66's table")
    reading = masks.read(later, prebleach=regional.RegionalState(IDS, PREBLEACH, "measured"))
    assert reading["region_ids"] == IDS and reading["times_s"] == TIMES
    assert reading["amounts_source"] == "FR-66's table"
    assert reading["prebleach_source"] == "measured"
    assert (reading["prebleach_kind"], reading["prebleach_row_s"]) == ("supplied state", None)
    assert reading["prebleach_floor_fmol"] == 0.0
    assert reading["not_modelled"] == fluorescence.NOT_MODELLED
    assert reading["masks"]["tilted"]["fractions"] == (1.0, 0.5, 0.0)
    assert all(isinstance(v, (float, str, tuple, dict, type(None))) for v in reading.values())
    row = later.state(60.0)
    assert row.reference_row_s == 60.0 and row.source == "the row at t = 60.0 s of: FR-66's table"
    own = masks.read(later, prebleach=row)
    assert (own["prebleach_kind"], own["prebleach_row_s"]) == ("reference row", 60.0)
    _reads(own, {"tilted": ((1.0, 1.125), 1.125, (1.0 / 1.125, 1.0))})
    other = regional.RegionalAmounts(IDS, (5.0,), [PREBLEACH], "another run")
    assert masks.read(later, prebleach=other.state(5.0))["prebleach_kind"] == "reference row"
    copied = regional.RegionalState(IDS, row.amounts_fmol, row.source)
    assert masks.read(later, prebleach=copied)["prebleach_kind"] == "supplied state"
    dim = regional.RegionalState(IDS, (0.1, 0.2, 0.1), "dim")
    assert masks.read(later, prebleach=dim)["masks"]["whole"]["ratio"][0] > 1


def test_fr66_bright_amounts_refuse_what_no_region_holds(first_test, run, monkeypatch):
    """Row F's refusals (the note's §5): an unknown species, an unlabelled one, an unknown or
    repeated label, an unknown node, a held bath, a node named twice or in two regions, an empty
    region, regions not given as pairs, a missing column, a column cut along any of its axes, a
    definition with no label owner, and a planted pool of the species."""
    spec, _, _, path = first_test
    with np.load(path) as saved:
        columns = dict(saved)
    one = [("donor", ["donor"])]
    for change, message in (
        (dict(species="X"), "Unknown species 'X'"),
        (dict(species="P_L"), "P_L is not labelled .*given to RegionalAmounts as arrays"),
        (dict(labels=("nowhere",)), "P has no labels \\['nowhere'\\]"),
        (dict(labels=("donor", "donor")), "The labels \\['donor'\\] are named more than once"),
        (dict(labels="donor"), "The labels are a sequence of label IDs"),
        (dict(labels=()), "No label of P is selected"),
        (dict(regions=[("r", ["nowhere"])]), "Unknown nodes \\['nowhere'\\]"),
        (dict(regions=[("r", ["bath"])]), "Held baths \\['bath'\\]"),
        (dict(regions=[("a", ["donor"]), ("b", ["receiver", "donor"])]),
         "Nodes \\['donor'\\] are named twice, in one region or in two"),
        (dict(regions=[("a", ["donor", "donor"])]), "Nodes \\['donor'\\] are named twice"),
        (dict(regions=[("a", [])]), "Region 'a' names no node"),
        (dict(regions={"donor": ["donor"]}), "an ordered sequence of \\(region ID, nodes\\) pairs"),
        (dict(regions=[("a", "donor")]), "Region 'a': its nodes are a sequence of node IDs"),
        (dict(regions=["donor"]), "Each region is a \\(region ID, nodes\\) pair, not 'donor'"),
        (dict(regions=[("", ["donor"])]), "a region ID is a nonblank string, not ''"),
        (dict(spec=run[0]), "The definition declares no label owner"),
    ):  # fmt: skip
        given = dict(spec=spec, columns=columns, species="P", labels=("donor",), regions=one)
        with pytest.raises(ValueError, match=message):
            bright.bright_amounts(**(given | change))
    missing = {k: v for k, v in columns.items() if k != "observed_label_share"}
    with pytest.raises(ValueError, match="lack \\['observed_label_share'\\]"):
        bright.bright_amounts(spec, missing, "P", ["donor"], one)
    for name, cut, shape, declared in (
        ("observed_extracellular_amount", np.s_[:, :, 1:], (2, 7, 2), (2, 7, 3)),
        ("observed_amount", np.s_[:, 1:], (2, 6, 1), (2, 7, 1)),
        ("observed_label_outside_share", np.s_[:, :, :1], (2, 1, 1, 3), (2, 1, 2, 3)),
        ("observed_label_share", np.s_[:1], (1, 1, 2, 1), (2, 1, 2, 1)),
    ):
        message = f"The column {name} has the axes {shape}, not the definition's {declared}"
        with pytest.raises(ValueError, match=re.escape(message)):
            bright.bright_amounts(spec, columns | {name: columns[name][cut]}, "P", ["donor"], one)
    entries = composite_spec.entries
    pool = SimpleNamespace(
        LAW_ID="tests.operator.planted_pool@1",
        LABEL_OWNER=False,
        LABEL_POOLS=True,
        SPLIT=False,
        EVENT=False,
        label_pools=lambda declaration: (("hold_0", "P", "cell_0"),),
        label_collectors=Operator().label_collectors,  # The contract's idle default (FR-57).
    )
    monkeypatch.setattr(composite_spec, "entries", lambda s: (*entries(s), (pool, None, None)))
    held = "P is held off its nodes, in [\"tests.operator.planted_pool@1's hold_0\"]"
    with pytest.raises(ValueError, match=re.escape(held)):
        bright.bright_amounts(spec, columns, "P", ["donor"], one)
