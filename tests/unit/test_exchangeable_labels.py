"""FR-58: a label on an exchangeable group, carried through the reactions' conversions by K1
(docs/EXCHANGEABLE_LABEL_DESIGN.md; cells.operator.neutral_arrival_labels@1's `groups`).

Host rows only, in NumPy, with no world compiled (D224: a new file, since the labels file's compiled
world has little room under the tier cap; its compiled rows are there, in
tests/unit/test_neutral_arrival_labels.py). The worlds are validation/labels/group_fixtures.py's,
each the note's case, stepped through the reactions' own half-step and the owner's update
(group_fixtures.host_run). The frozen values are the note's §10, from 60-digit matrix exponentials
(fr58-design-20261125/probe/reference.py).

- N1 to N10, each against its frozen value, its closed form or its identity, with the plant that
  breaks it.
- The refusals by name (§8), the allow-list beside groups (D327, D437) with each admitted partner's
  host row, the attached options and batches refused, and the one accessor's completeness row.
- The readout (cells.assays.group_amounts) and the group rows' IDs.
"""

import ast
import copy
import inspect
import math
from pathlib import Path

import numpy as np
import pytest

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import ConfigError, parse_spec
from cells.numerics import label_shares as ls
from cells.operators import species_labels as sl
from cells.registry.models import get_model
from validation.labels import group_fixtures as gf

EPS = math.ulp(1.0)
U = 2.0**-53
TOTAL = 32  # The rounding class's constant (§9): 32 (S + 8) u times the copies.


def run(case, steps=128, **kw):
    raw, groups = case
    return gf.host_run(gf.with_groups(raw, groups), steps, **kw)


def total_bound(steps, copies=1):
    return TOTAL * (steps + 8) * U * copies


# ------------------------------------------------------------------ N1 to N10


def test_the_example_holds_its_frozen_value_total_and_first_arrival():
    """FR-58's example in the cell (§10): X on H-X is the scheme's frozen value at rounding, 2.2e-8
    from the analytic curve at 1/64 s; each label's total stays 1; the net extent is exactly 0.
    N10, the first step (two half-steps), is 0.01538338519923046, a mean of 0.98454 fmol/s: the
    label arrives at the one-way rate, where a net-rate reader and today's arrival-label rule both
    read 0 (the plants)."""
    spec, _, p, state = run(gf.example())
    x = gf.copies_of(spec, p, state, "X/HX", "cell_0")
    assert x == pytest.approx(0.43233238016329959, rel=1e-13, abs=1e-15)
    assert abs(x - 0.43233235838169365) == pytest.approx(2.2e-8, rel=0.05)
    total = gf.copies_of(spec, p, state, "X/GX", "cell_0") + x
    assert abs(total - 1.0) <= total_bound(128)
    assert np.asarray(state.reaction_extent_fmol)[0] == 0.0
    spec, _, p, first = run(gf.example(), 2)
    assert gf.copies_of(spec, p, first, "X/HX", "cell_0") == pytest.approx(
        0.01538338519923046, rel=1e-13, abs=1e-17
    )
    for plant in (net_rate_reader, None):
        kw = {"on_stages": plant} if plant else {"groups": False}
        spec, _, p, planted = run(gf.example(), 2, **kw)
        assert gf.copies_of(spec, p, planted, "X/HX", "cell_0") == 0.0


def net_rate_reader(stages):
    """Plant: only the net moves, forward or back."""
    f, r = stages.forward, stages.reverse
    return stages._replace(forward=np.maximum(f - r, 0.0), reverse=np.maximum(r - f, 0.0))


def test_n1_a_net_conversion_meets_its_closed_form_at_third_order():
    """N1: A-X + B <-> A + B-X from 2, 1, 0.5 and 0.5 fmol. On B-X, 0.75 (1 - e^-1.5t) + 0.35
    (e^-1.5t - e^-4t) = 0.65433746232957111 at 1 s, within 4.2e-8 at 1/64 s, the error falling 7 to
    9 times per halving. Planted, the reverse dropped moves 0.75 of the label and breaks the
    total."""
    errors = []
    for steps in (64, 128, 256):
        spec, _, p, state = run(gf.n1(), steps, h=1.0 / steps)
        errors.append(abs(gf.copies_of(spec, p, state, "X/BX", "cell_0") - 0.65433746232957111))
        total = sum(gf.copies_of(spec, p, state, f"X/{c}", "cell_0") for c in ("AX", "BX"))
        assert abs(total - 2.0) <= total_bound(steps, 2)
    assert errors[1] == pytest.approx(4.2e-8, rel=0.1)
    assert all(7 <= a / b <= 9 for a, b in zip(errors, errors[1:], strict=False))
    spec, _, p, planted = run(gf.n1(), on_stages=lambda s: s._replace(reverse=0.0 * s.reverse))
    total = sum(gf.copies_of(spec, p, planted, f"X/{c}", "cell_0") for c in ("AX", "BX"))
    assert abs(total - 2.0) > 1e-3


def test_n2_n3_n4_meet_their_frozen_scheme_values():
    """N2, the driven cycle; N3, the sink (B-X lost at its shares, made at the base); N4, two copies
    on PP. Each at rounding of its frozen scheme value, with its plant: the cycle's map transposed;
    losses taken at the base; copies read as 1."""
    spec, _, p, state = run(gf.n2())
    frozen = (0.37847838072252778, 0.48004349909425589, 0.14147812018321633)
    for c, value in zip("ABC", frozen, strict=True):
        assert gf.copies_of(spec, p, state, f"X/{c}", "cell_0") == pytest.approx(
            value, rel=1e-13, abs=1e-16
        )
    spec, _, p, planted = run(gf.n2(), on_layout=transposed_map)
    assert abs(gf.copies_of(spec, p, planted, "X/B", "cell_0") - 0.48004349909425589) > 1e-2
    spec, _, p, state = run(gf.n3())
    for c, value in (("AX", 0.53249624361783004), ("BX", 0.32481115304006911)):
        assert gf.copies_of(spec, p, state, f"X/{c}", "cell_0") == pytest.approx(
            value, rel=1e-13, abs=1e-16
        )
    spec, _, p, state = run(gf.n3(), owner_advance=losses_at_the_base)
    assert abs(gf.copies_of(spec, p, state, "X/BX", "cell_0") - 0.32481115304006911) > 1e-2
    spec, _, p, state = run(gf.n4())
    assert gf.copies_of(spec, p, state, "Q/P", "cell_0") == pytest.approx(
        0.63347534218183401, rel=1e-13, abs=1e-16
    )
    spec, _, p, state = run(gf.n4(copies=1))
    assert abs(gf.copies_of(spec, p, state, "Q/P", "cell_0") - 0.63347534218183401) > 0.1


def transposed_map(p):
    """Plant: every carry's source and destination swapped."""
    return p._replace(
        label_conversion_source=p.label_conversion_destination,
        label_conversion_destination=p.label_conversion_source,
    )


def losses_at_the_base(owner, start, new, moves, p, report):
    """Plant: a sink's copies leave at the base label, not at the carrier's shares (the sink's
    entries made sources of base copies at the same row, with their amount negated)."""
    stages, arrival = report
    lost = p.label_conversion_destination < 0
    q = p._replace(
        label_conversion_source=np.where(lost, -1, p.label_conversion_source),
        label_conversion_destination=np.where(lost, p.label_conversion_source,
                                              p.label_conversion_destination),
        label_conversion_count=np.where(lost, -p.label_conversion_count, p.label_conversion_count),
    )  # fmt: skip
    base = np.zeros_like(arrival)
    base[:, 0] = 1.0
    return owner.advance(start, new, moves, q, xp=np, stages=(stages, base))


def test_n5_one_way_keeps_the_donors_shares_and_back_does_not_unmix():
    """N5: a driven A-X + B -> A + B-X for half a second, then its reverse. In each phase the
    donor's shares are kept bit for bit (nothing arrives at it), and the receiver's labelled copies
    are its start ones plus the donor's share times what it received, at rounding. Planted, the
    receiver's share carried in place of the donor's moves the donor's shares."""
    raw, groups = gf.n5()
    spec, _, p, half = gf.host_run(gf.with_groups(raw, groups), 64)
    share = np.asarray(half.label_share)
    assert share[0, :, 0].tolist() == [0.3, 0.7]  # A-X, the donor: bit for bit.
    ids = list(spec.model.species_ids)
    moved = float(half.amount_increment[ids.index("BX"), 0])
    x = gf.copies_of(spec, p, half, "X/BX", "cell_0")
    assert x == pytest.approx(0.2 + 0.7 * moved, rel=1e-14, abs=1e-16)
    _, _, _, back = gf.host_run(gf.with_groups(raw, groups), 128)
    assert np.asarray(back.label_share)[1, :, 0].tolist() == np.asarray(
        half.label_share
    )[1, :, 0].tolist()  # B-X, the donor in the second phase: its shares kept.
    _, _, _, planted = gf.host_run(gf.with_groups(raw, groups), 64,
                                   owner_advance=receivers_share)  # fmt: skip
    assert np.asarray(planted.label_share)[0, :, 0].tolist() != [0.3, 0.7]


def receivers_share(owner, start, new, moves, p, report):
    """Plant: each carry takes its destination's share, not its source's (the kernel's donor and
    taker read swapped, through the kernel with its pairs transposed and its amounts swapped)."""
    stages, arrival = report
    swapped = stages._replace(forward=stages.reverse, reverse=stages.forward)
    return owner.advance(start, new, moves, transposed_map(p), xp=np, stages=(swapped, arrival))


def test_n6_the_group_equals_explicit_label_rows():
    """N6: the exchange from shares 0.7 and 0.2, labelled as a group, and as explicit label rows
    whose labelled forms are species of their own: the group's labelled copies on H-X equal the
    explicit HXt at rounding (a different path through the engine). Planted, the receiver's share
    for the donor's departs from it."""
    (grouped, groups), explicit = gf.n6()
    spec, _, p, state = gf.host_run(gf.with_groups(grouped, groups), 128)
    group_value = gf.copies_of(spec, p, state, "X/HX", "cell_0")
    spec_e = parse_spec(explicit)
    model = get_model(spec_e.model)
    s, q = model.initial_values(spec_e)
    (op,) = [o for o in model.operators if o.LAW_ID == gf.REACTIONS]
    control = model.CONTROL_TYPE(*(np.asarray(v)[0] for v in cs.control_values(spec_e, [0.0])))
    for _ in range(128):
        s, ok = op.half_step(s, gf.H, control, q, xp=np)
        assert bool(ok)
    k = list(spec_e.model.species_ids).index("HXt")
    explicit_value = float(q.amount_reference[k, 0] + s.amount_increment[k, 0])
    assert group_value == pytest.approx(explicit_value, rel=1e-13, abs=1e-16)
    spec, _, p, planted = gf.host_run(gf.with_groups(grouped, groups), 128,
                                      owner_advance=receivers_share)  # fmt: skip
    assert abs(gf.copies_of(spec, p, planted, "X/HX", "cell_0") - explicit_value) > 1e-3


def test_n7_the_domain_holds_on_random_networks_from_traces():
    """N7 (a proved bound, D437 Q10): random networks of two to four carriers, some at a trace, at
    and near the reactions' stage edge. Every share stays in [0, 1], each row's labels sum to its
    copies at rounding, and each label's total over the carriers is kept within the rounding
    class. Planted, an explicit carry at the donor's start shares (one stage, no K1) leaves the
    domain."""
    rng = np.random.default_rng(58)
    negatives = 0
    for trial in range(6):
        spec, p, state, report, start = random_half_step(rng)
        new = sl.advance_groups(start, state, *report, p, xp=np)
        for shares in (np.asarray(new.label_share), np.asarray(new.label_outside_share)):
            assert np.all(shares >= 0) and np.all(shares <= 1), trial
            assert np.all(np.abs(shares.sum(axis=1) - 1) <= ls.SHARE_ULPS * EPS), trial
        assert np.all(np.asarray(new.label_closure_relative) <= 64 * EPS), trial
        negatives += explicit_carry_goes_negative(start, report, p)
    assert negatives > 0


def random_half_step(rng):
    """A random closed exchange A_i-X + B <-> A_i + B-X between two to four carriers of X, at
    random amounts (one at a 1e-9 fmol trace), with a half-step at 0.45 of the stage edge."""
    count = int(rng.integers(2, 5))
    names = [f"C{k}" for k in range(count)]
    amounts = 10.0 ** rng.uniform(-1, 1, count)
    amounts[int(rng.integers(count))] = 1e-9
    profile = {n: (a, 1.0) for n, a in zip(names, amounts, strict=True)}
    profile["B"] = (1.0, 1.0)
    moieties = {n: {"Xg": 1} for n in names}
    moieties["B"] = {"Bb": 1}
    reactions = [
        gf.rfx.passive(f"r{k}", {"cells": ["cell_0"]}, {names[k]: 1}, {names[k + 1]: 1},
                       float(10.0 ** rng.uniform(-1, 1)))
        for k in range(count - 1)
    ]  # fmt: skip
    raw = gf.reactions_world(profile, moieties, reactions)
    start = {"cell_0": {"unlabelled": 0.5, "tracer": 0.5}}
    groups = [gf.group("X", "Xg", [gf.carrier(n, 1, start) for n in names])]
    spec = parse_spec(gf.with_groups(raw, groups))
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    (op,) = [o for o in model.operators if o.LAW_ID == gf.REACTIONS]
    control = model.CONTROL_TYPE(*(np.asarray(v)[0] for v in cs.control_values(spec, [0.0])))
    labels = model.label_owner.labels(control, p)
    from cells.operators import species_reactions as sr

    edge = sr.stage_report(state, control, p, 1.0)["start_rate_per_s"]
    h = 0.45 / edge  # dt L = 0.9 at the start: inside the stage condition, near its edge.
    new, ok, moves, stages = op.half_step(state, h, control, p, xp=np, labels=labels, stages=True)
    assert bool(ok)
    advanced = model.label_owner.advance(state, new, moves, p, xp=np)
    return spec, p, advanced, (stages, labels[1]), state


def explicit_carry_goes_negative(start, report, p):
    """The plant's domain: one explicit carry of the half-step's whole one-way amounts at the
    donors' start shares (no stages) gives a negative labelled amount somewhere."""
    stages, _ = report
    forward = stages.forward.sum(axis=0) * 1.0
    reverse = stages.reverse.sum(axis=0) * 1.0
    first = p.label_rows.shape[0] - p.label_group_copies.shape[0]
    shares = np.concatenate((start.label_share, start.label_outside_share), axis=2)[first:]
    held = np.asarray(stages.amounts)[0, first:, :]
    x = held[:, None, :] * shares
    src, dst = p.label_conversion_source, p.label_conversion_destination
    node, count, route = p.label_conversion_node, p.label_conversion_count, p.label_conversion_route
    for e in range(src.shape[0]):
        if src[e] < 0 or dst[e] < 0:
            continue
        f, r = count[e] * forward[route[e]], count[e] * reverse[route[e]]
        a, b = shares[src[e], :, node[e]].copy(), shares[dst[e], :, node[e]].copy()
        x[dst[e], :, node[e]] += f * a - r * b
        x[src[e], :, node[e]] -= f * a - r * b
    return int(np.any(x < -1e-12))


def test_n9_both_legal_tables_follow_their_own_maps():
    """N9: P + Q <-> R + S, two carriers a side, so two legal maps, each declared. With P to R, P's
    label reaches R and never S; with P to S, the reverse; each at rounding of the scheme's closed
    form for one pair, (1 - R(z)^S)/2 (§6.3)."""
    expected = gf.scheme_pair(1.0, 1.0, 1.0, gf.H, 128)
    for table, target, other in (("PR", "R", "S"), ("PS", "S", "R")):
        spec, _, p, state = run(gf.n9(table))
        assert gf.copies_of(spec, p, state, f"Z/{target}", "cell_0") == pytest.approx(
            expected, rel=1e-13, abs=1e-16
        )
        assert gf.copies_of(spec, p, state, f"Z/{other}", "cell_0") == 0.0


def test_each_group_takes_its_own_map():
    """The second group (Y, G's body) is carried on its own map, to G, not on X's to H-X. Planted,
    Y given X's map puts Y's label on X's H-X row."""
    spec, _, p, state = run(gf.example())
    assert gf.copies_of(spec, p, state, "Y/G", "cell_0") == pytest.approx(
        0.43233238016329959, rel=1e-13, abs=1e-15
    )

    def y_on_x(p):  # Y's entries (sources 2) sent to X's H-X row (1).
        y = p.label_conversion_source == 2
        return p._replace(label_conversion_destination=np.where(
            y, 1, p.label_conversion_destination))  # fmt: skip

    spec, _, p, planted = run(gf.example(), on_layout=y_on_x)
    assert gf.copies_of(spec, p, planted, "Y/G", "cell_0") == 0.0


def test_the_closure_cannot_see_both_directions_halved_but_the_value_can():
    """Both directions halved keep every total and the closure (the net is 0 at equilibrium), and
    the frozen value catches them: 0.31606 for 0.43233."""
    spec, _, p, planted = run(
        gf.example(),
        on_stages=lambda s: s._replace(forward=0.5 * s.forward, reverse=0.5 * s.reverse),
    )
    total = sum(gf.copies_of(spec, p, planted, f"X/{c}", "cell_0") for c in ("GX", "HX"))
    assert abs(total - 1.0) <= total_bound(128)
    assert gf.copies_of(spec, p, planted, "X/HX", "cell_0") == pytest.approx(0.31606, abs=1e-5)


def test_the_physics_is_the_unlabelled_runs_bit_for_bit():
    """The twin on the host: with groups, every field the reactions write is the run without the
    label owner's, bit for bit. Planted, one ulp written into a carrier's amount is caught."""
    raw, groups = gf.example()
    _, _, _, labelled = gf.host_run(gf.with_groups(raw, groups), 32)
    plain_raw = gf.with_groups(raw, groups)
    plain_raw["model"]["operators"] = [o for o in plain_raw["model"]["operators"]
                                       if o["law"] != gf.LAW]  # fmt: skip
    spec = parse_spec(plain_raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    (op,) = [o for o in model.operators if o.LAW_ID == gf.REACTIONS]
    control = model.CONTROL_TYPE(*(np.asarray(v)[0] for v in cs.control_values(spec, [0.0])))
    for _ in range(32):
        state, ok = op.half_step(state, gf.H, control, p, xp=np)
    for name in type(state)._fields:
        assert np.asarray(getattr(state, name)).tobytes() == np.asarray(
            getattr(labelled, name)).tobytes(), name  # fmt: skip

    def one_ulp(owner, start, new, moves, p, report):
        out = owner.advance(start, new, moves, p, xp=np, stages=report)
        bumped = np.array(out.amount_increment, copy=True)
        bumped[list(np.asarray(p.label_rows))[1], 0] = np.nextafter(bumped[1, 0], np.inf)
        return out._replace(amount_increment=bumped)

    _, _, _, planted = gf.host_run(gf.with_groups(raw, groups), 32, owner_advance=one_ulp)
    bumped = np.asarray(planted.amount_increment).tobytes()
    assert bumped != np.asarray(state.amount_increment).tobytes()


def test_a_restart_keeps_the_group_rows():
    """A checkpoint's group rows through a written snapshot are kept bit for bit (the restart
    carries label_share). Planted, group rows reset to the base at a resume are caught."""
    from cells.records.io import load_snapshot, write_snapshot

    raw, groups = gf.example()
    spec, model, p, state = gf.host_run(gf.with_groups(raw, groups), 16)
    from cells.execution.runner import Checkpoint

    checkpoint = Checkpoint(state, p, 8 * spec.execution.dt, 8, 0, None)
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        write_snapshot(Path(folder) / "c", spec, checkpoint)
        loaded = load_snapshot(Path(folder) / "c")
    kept = np.asarray(loaded.checkpoint.state.label_share)
    assert kept.tobytes() == np.asarray(state.label_share).tobytes()
    reset = kept.copy()
    reset[:, 0, :], reset[:, 1:, :] = 1.0, 0.0
    assert reset.tobytes() != np.asarray(state.label_share).tobytes()


# ------------------------------------------------------------------ the router's report (N8)


def test_n8_a_row_given_twice_in_the_routers_report_dilutes_each_alike():
    """N8 (FR-44's example on the router, which took the wash's place, D437): G-X labelled both as a
    species row and as a group's carrier at ecs_0, 25 % tracer; a wash-form exchange of a quarter
    of the node dilutes both to 18.75 %, exactly, and leaves every other row's shares bit for bit.
    Planted, skipping the second entry of a row given twice leaves the group's carrier at 25 %."""
    from validation.liquid_routing import takeover
    from validation.tissue import wash_schedule_fixtures as wfx

    raw, groups = gf.example(nodes={"ecs_0": {"unlabelled": 0.75, "tracer": 0.25}})
    labelled = gf.with_groups(
        raw, groups,
        species=[("GX", ["base", "tracer"], {"ecs_0": {"base": 0.75, "tracer": 0.25}})],
    )  # fmt: skip
    ids = [s["id"] for s in labelled["model"]["species"]]
    buffer = {name: node["initial_amount_fmol"][name] / node["volume_pL"]
              for node in labelled["model"]["extracellular"] if node["id"] == "ecs_0"
              for name in ids if name in ("GX", "H", "G", "HX")}  # fmt: skip
    washed = wfx.with_wash(labelled, ["ecs_0"], [(0.5, "ecs_0", 0.25, buffer)])
    routed = takeover.router_side(washed)
    spec = parse_spec(routed)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [0.5])))
    (op,) = [o for o in model.events if o.LAW_ID == "cells.operator.liquid_routing@1"]
    rows = model.label_owner.rows(p)
    new, ok, report = op.event(state, control, p, xp=np, labels=rows)
    assert bool(ok)
    after = model.label_owner.advance_event(state, new, report, control, p, kind="exchanged", xp=np)
    k = [o.id for o in spec.model.extracellular].index("ecs_0")
    shares = np.asarray(after.label_outside_share)
    before = np.asarray(state.label_outside_share)
    (owner,) = [d for o, d, _ in cs.entries(spec) if o.LABEL_OWNER]
    names = [r.id for r in sl.labelled_rows(sl.derived(spec, owner)[0])]
    for row in ("GX", "X/GX", "Y/GX"):
        assert shares[names.index(row), 1, k] == pytest.approx(0.1875, rel=4 * EPS), row
    for row in ("X/HX", "Y/G"):
        assert shares[names.index(row)].tobytes() == before[names.index(row)].tobytes(), row
    second = np.arange(len(names))[:, None] == names.index("X/GX")
    skipped = report._replace(removed=np.where(second, 0.0, report.removed))
    planted = model.label_owner.advance_event(state, new, skipped, control, p, kind="exchanged",
                                              xp=np)  # fmt: skip
    assert np.asarray(planted.label_outside_share)[names.index("X/GX"), 1, k] > 0.2


# ------------------------------------------------------------------ refusals by name (§8)


def example_with(edit=None, *, groups_edit=None, species=()):
    raw, groups = gf.example()
    groups = copy.deepcopy(groups)
    if groups_edit is not None:
        groups_edit(groups)
    out = gf.with_groups(raw, groups, species=species)
    if edit is not None:
        edit(out)
    return out


def _owner(raw):
    (owner,) = [o for o in raw["model"]["operators"] if o["law"] == gf.LAW]
    return owner


REFUSALS = {
    "empty groups": (lambda r: _owner(r).update(groups=[]), "groups is a non-empty list"),
    "unknown species": (
        lambda r: _owner(r)["groups"][0]["carriers"][1].update(species="Nope"),
        "a species the model does not declare",
    ),
    "copies not a positive integer": (
        lambda r: _owner(r)["groups"][0]["carriers"][1].update(copies=1.5),
        "copies are a positive integer",
    ),
    "shares that do not sum to 1": (
        lambda r: _owner(r)["groups"][0]["carriers"][0]["initial"][0].update(
            shares={"tracer": 0.5}),
        "sum to 1",
    ),
    "shares at a held bath": (
        lambda r: _owner(r)["groups"][0]["carriers"][0]["initial"].append(
            dict(node="bath", shares={"tracer": 1.0})),
        "a held bath",
    ),
    "a group declared twice": (
        lambda r: _owner(r)["groups"].append(copy.deepcopy(_owner(r)["groups"][0])),
        "declares a group twice",
    ),
    "a carrier listed twice": (
        lambda r: _owner(r)["groups"][0]["carriers"].append(
            copy.deepcopy(_owner(r)["groups"][0]["carriers"][1])),
        "lists its carrier HX twice",
    ),
    "a species not in the network": (
        lambda r: _owner(r)["groups"][0]["carriers"].append(gf.carrier("S")),
        "a species the network does not list",
    ),
    "a moiety its carriers do not cover": (
        lambda r: _owner(r)["groups"][0]["carriers"].pop(1),
        "do not cover moiety Xg",
    ),
    "unbalanced": (
        lambda r: (_owner(r)["groups"][0].update(moiety=None),
                   _owner(r)["groups"][0]["carriers"].pop(1)),
        "takes 1 copies of it and makes 0: declare the missing carrier",
    ),
    "a declared map the rule resolves": (
        lambda r: _owner(r)["groups"][0].update(
            conversions=[dict(reaction="swap", pairs=[["GX", "HX", 1]])]),
        "resolved by rule; omit it",
    ),
    "a map naming a reaction not in the network": (
        lambda r: _owner(r)["groups"][0].update(
            conversions=[dict(reaction="elsewhere", pairs=[["GX", "HX", 1]])]),
        "not a closed reaction of the network",
    ),
    "a schedule for an unknown carrier": (
        lambda r: r["experiment"].update(label_arrivals=[
            dict(group="X", carrier="Nope", schedule=[dict(time=0.0, label="tracer")])]),
        "names a carrier group X does not list",
    ),
    "species omitted as an empty list beside groups": (
        lambda r: _owner(r).update(species=[]),
        "omit it where groups alone are labelled",
    ),
}


@pytest.mark.parametrize("name", REFUSALS)
def test_each_malformed_group_is_refused_by_name(name):
    edit, words = REFUSALS[name]
    with pytest.raises(ConfigError, match=words.replace("(", r"\(").replace(")", r"\)")):
        cs_world = example_with(edit)
        spec = parse_spec(cs_world)
        get_model(spec.model).initial_values(spec)


def test_two_legal_maps_need_a_declaration_and_a_wrong_one_is_refused():
    """§8 item 5: N9's reaction undeclared is ambiguous; a declared table with other sums, or a
    pair it does not take from and make on, is refused; and a carrier on both sides is refused."""
    raw, groups = gf.n9("PR")
    groups[0].pop("conversions")
    with pytest.raises(ConfigError, match="two or more legal maps"):
        parse_spec(gf.with_groups(raw, groups))
    raw, groups = gf.n9("PR")
    groups[0]["conversions"][0]["pairs"] = [["P", "R", 2]]
    with pytest.raises(ConfigError, match="moves 2 copies at P"):
        parse_spec(gf.with_groups(raw, groups))
    raw, groups = gf.n9("PR")
    groups[0]["conversions"][0]["pairs"] = [["R", "P", 1], ["Q", "S", 1]]
    with pytest.raises(ConfigError, match="which it does not take from and make on"):
        parse_spec(gf.with_groups(raw, groups))
    raw = gf.reactions_world(
        {"A": (1.0, 1.0), "B": (1.0, 1.0)}, {"A": {"Xg": 1}, "B": {"Xg": 1}},
        [gf.rfx.passive("both", {"cells": ["cell_0"]}, {"A": 2}, {"A": 1, "B": 1}, 1.0)],
    )  # fmt: skip
    groups = [gf.group("X", "Xg", [gf.carrier("A", 1, gf.TRACED), gf.carrier("B", 1)])]
    with pytest.raises(ConfigError, match="has its carrier A on both sides"):
        parse_spec(gf.with_groups(raw, groups))


def test_a_group_no_closed_reaction_carries_is_refused():
    """§8 item 2: a group whose carriers no closed reaction carries between is a species label."""
    raw = gf.reactions_world(
        {"A": (1.0, 1.0)}, {"A": {"Xg": 1}},
        [gf.rfx.mass_action("lose", {"cells": ["cell_0"]}, {"A": 1}, {}, 1.0)],
    )  # fmt: skip
    groups = [gf.group("X", "Xg", [gf.carrier("A", 1, gf.TRACED)])]
    with pytest.raises(ConfigError, match="declare it under species"):
        parse_spec(gf.with_groups(raw, groups))


# ------------------------------------------------------------------ the allow-list (D327, D437)


def test_beside_groups_only_the_partners_are_admitted_and_the_rest_refused_by_name(monkeypatch):
    """GROUP_PARTNERS are nine laws (eight, with availability's two versions). Every other
    operator law the label owner admits today (the gene unit, the site operator and the four that
    move no amount) is refused beside groups, all named in one message (D327, D437); each partner's
    host row is the next test's."""
    from types import SimpleNamespace

    assert len(sl.GROUP_PARTNERS) == 9 and len(set(sl.GROUP_PARTNERS)) == 9
    spec = parse_spec(example_with())
    assert sl.partner_errors(spec) == []
    refused = (
        "cells.operator.templated_polymerisation@1",
        "cells.operator.site_occupancy@1",
        "cells.operator.membrane_entity_state@1",
        "cells.operator.cytoplasmic_bridge_closure@1",
        "cells.operator.k_anion_symport_mass_action@1",
        "cells.operator.site_occupant_replacement@1",
    )
    real = cs.entries
    extra = [(SimpleNamespace(LAW_ID=law, LABEL_OWNER=False), None, None) for law in refused]
    monkeypatch.setattr(sl.composite_spec, "entries", lambda s: [*real(s), *extra])
    (message,) = sl.partner_errors(spec)
    assert sl.NOT_A_GROUP_PARTNER in message and all(law in message for law in refused)


@pytest.mark.parametrize("partner", gf.PARTNERS)
def test_each_partner_beside_groups_parses_binds_and_steps(partner):
    """Each admitted partner beside groups, with its check (D327, D437): the composition parses,
    binds and takes four valid host steps of the composite (split_step, NumPy), every group row's
    shares stay a partition in [0, 1], and every report closes at rounding (the closure
    diagnostic). Their worlds are group_fixtures.partner_world's: turnover making a carrier, the
    exchange exporting one, a replaced cell, the compartment, water's swelling cell, the coupling's
    two versions (the second routed onto the reaction's multiplier), and the router's exchange (N8
    above)."""
    spec = parse_spec(gf.partner_world(partner))
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    dt = spec.execution.dt
    for k in range(4):
        control = model.CONTROL_TYPE(*(np.asarray(v)[0] for v in cs.control_values(spec, [k * dt])))
        state, ok = model.split_step(state, dt, control, p, xp=np)
        assert bool(ok), (partner, k)
    for shares in (np.asarray(state.label_share), np.asarray(state.label_outside_share)):
        assert np.all(shares >= 0) and np.all(shares <= 1), partner
        assert np.all(np.abs(shares.sum(axis=1) - 1) <= ls.SHARE_ULPS * EPS), partner
    assert np.all(np.asarray(state.label_closure_relative) <= 64 * EPS), partner


@pytest.mark.parametrize("option", ["energy_check", "projective", "fine_windows", "batch"])
def test_x2_the_projective_mode_fine_windows_and_batches_are_refused_by_name(option):
    """D437: X2, the projective mode and fine windows, attached after the definition's checks, are
    refused at binding; a batch (batch execution or vector windows) by the signature."""
    spec = parse_spec(example_with())
    model = get_model(spec.model)
    owner = model.label_owner
    (declaration,) = [d for o, d, _ in cs.entries(spec) if o.LABEL_OWNER]
    if option == "batch":
        with pytest.raises(ConfigError, match=sl.GROUP_OPTION):
            owner.batch_signature(declaration)
        return
    from types import SimpleNamespace

    attached = SimpleNamespace(**{**vars(spec), option: object()})
    with pytest.raises(ConfigError, match=sl.GROUP_OPTION):
        owner.initial_values(attached, declaration, (), None, None)


# ------------------------------------------------------------------ the one accessor


ROWS_READERS = {  # Functions that read declaration.species for its species rows alone, each why.
    "labelled_rows": "builds the rows: species rows first",
    "species_names": "the accessor's species list: species rows' and then carriers'",
    "derived": "amendment G's producers: species rows only",
    "_species_to_dict": "writes the species rows",
    "labels_to_dict": "the types check",
    "parse_arrivals": "species rows' schedules by species ID",
    "source_controls": "a source reporter's species (refused beside groups)",
    "bind": "pool positions by species (the gene unit, refused beside groups)",
    "batch_signature": "refused beside groups before it reads them",
    "summary": "the species rows' summary; groups have their own",
}


def _species_readers(source):
    tree = ast.parse(source)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for inner in ast.walk(node):
                if (isinstance(inner, ast.Attribute) and inner.attr == "species"
                        and isinstance(inner.value, ast.Name) and inner.value.id == "declaration"):
                    found.add(node.name)  # fmt: skip
    return found


def test_every_reader_of_what_is_labelled_goes_through_the_accessor():
    """The completeness row (the plan's §3.1, item 8): every function of the owner that reads
    declaration.species is one that wants the species rows alone, each with its reason; every check
    of what is labelled reads labelled_rows, so a carrier counts as labelled. Planted, a check that
    reads declaration.species directly is caught."""
    source = inspect.getsource(sl)
    readers = _species_readers(source)
    assert readers <= set(ROWS_READERS), sorted(readers - set(ROWS_READERS))
    planted = source + (
        "\n\ndef planted_check(declaration):\n    return [s.id for s in declaration.species]\n"
    )
    assert "planted_check" in _species_readers(planted) - set(ROWS_READERS)
    spec = parse_spec(example_with())
    assert sl.labelled_species(spec) == frozenset({"GX", "HX", "G"})


# ------------------------------------------------------------------ the readout and the IDs


def test_the_readout_gives_each_carriers_labelled_copies():
    """group_amounts: copies x amount x share at each saved row, each label's total over the
    carriers, and a column cut by a recording subset refused."""
    from cells.assays.group_amounts import group_amounts

    raw, groups = gf.n4()
    spec, _, p, state = gf.host_run(gf.with_groups(raw, groups), 128)
    ids = list(spec.model.species_ids)
    amount = (p.amount_reference + state.amount_increment)[None]
    outside = (p.extracellular_amount_reference + state.extracellular_amount_increment)[None]
    columns = dict(
        observation_times=np.array([1.0]),
        observed_amount=np.asarray(amount),
        observed_extracellular_amount=np.asarray(outside),
        observed_label_share=np.asarray(state.label_share)[None],
        observed_label_outside_share=np.asarray(state.label_outside_share)[None],
    )
    out = group_amounts(spec, columns)
    p_copies = out["groups"]["Q"]["carriers"]["P"]["cells"]["cell_0"]["tracer"][0]
    assert p_copies == gf.copies_of(spec, p, state, "Q/P", "cell_0")
    total = out["groups"]["Q"]["totals"]["tracer"][0]
    assert abs(total - 2.0) <= total_bound(128, 2)
    assert ids.index("PP") >= 0
    columns["observed_label_share"] = columns["observed_label_share"][:, :1]
    with pytest.raises(ValueError, match="refused rather than read by position"):
        group_amounts(spec, columns)


def test_a_group_rows_id_can_never_be_a_species_id():
    """<group>/<carrier id>: an identifier holds letters, digits, underscore and hyphen, never a
    slash, so every reader keyed by species ID keeps its meaning."""
    from cells.definitions.spec_values import identifier

    with pytest.raises(ConfigError):
        identifier("X/GX")
    spec = parse_spec(example_with(species=[("GX", ["base", "tracer"], {})]))
    sets = get_model(spec.model).label_owner.view_sets(
        spec, [d for o, d, _ in cs.entries(spec) if o.LABEL_OWNER][0])  # fmt: skip
    assert sets["label_species"]["ids"] == ("GX", "X/GX", "X/HX", "Y/GX", "Y/G")
    assert sets["label_species"]["carries"] == ("GX", "GX", "HX", "GX", "G")
