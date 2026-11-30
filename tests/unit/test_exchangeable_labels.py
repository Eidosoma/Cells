"""FR-58: a label on an exchangeable group, carried through the reactions' conversions by K1
(docs/EXCHANGEABLE_LABEL_DESIGN.md; cells.operator.neutral_arrival_labels@1's `groups`).

Host rows only, in NumPy, with no world compiled; the compiled rows are
tests/unit/test_exchangeable_labels_runs.py's. The worlds are validation/labels/group_fixtures.py's,
each the note's case, stepped through the reactions' own half-step and the owner's update
(group_fixtures.host_run). The frozen values are the note's §10, from 60-digit matrix exponentials
(fr58-design-20261125/probe/reference.py).

- N1 to N10, each against its frozen value, its closed form or its identity, with the plant that
  breaks it.
- A restart resumed from a written snapshot, bit for bit the uninterrupted run (§7.2), with its
  plant.
- A group's arrival schedule, one species at two positions by carrier ids (N4's closed form) and
  the definition's round trip with a declared map.
- The refusals by name (§8), the allow-list beside groups (D327, D437) with each admitted partner's
  parse and bind (their composite steps, held to the closure and the partition, are D327's probe:
  validation/labels/d327_groups.py), the seams of turnover, exchange and replacement@1, the
  attached options and batches refused, and the one accessor's completeness row.
- The readout (cells.assays.group_amounts) and the group rows' IDs.

Seconds and reason (D224): 46.22 s measured quietly and cold on one core at 7a40c308 (85 rows, tier
2: host rows only, the note's cases with their plants); each row added since L1 states its own.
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
from validation.labels import cycle_fixtures as cf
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
    spec, _, p, state = run(gf.n4(), on_layout=copies_read_as_one)
    assert abs(gf.copies_of(spec, p, state, "Q/P", "cell_0") - 0.63347534218183401) > 0.1


def copies_read_as_one(p):
    """Plant: every group row's copies, and every carry's count, read as 1 (a declaration that
    says so is refused at the definition as unbalanced)."""
    return p._replace(
        label_group_copies=np.ones_like(p.label_group_copies),
        label_conversion_count=np.ones_like(p.label_conversion_count),
    )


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
    receiver's share carried in place of the donor's breaks the receiver's identity."""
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
    with receivers_share():  # The donor keeps its shares by the guard; the receiver does not.
        spec, _, p, planted = gf.host_run(gf.with_groups(raw, groups), 64)
    moved = float(planted.amount_increment[ids.index("BX"), 0])
    assert abs(gf.copies_of(spec, p, planted, "X/BX", "cell_0") - (0.2 + 0.7 * moved)) > 1e-3


class receivers_share:
    """Plant: each carry takes its receiver's stage share in place of its donor's: the kernel's
    own source with that one line changed, in place of the kernel while the context lasts."""

    HONEST = "donor = share[src, :, node]"

    def __enter__(self):
        source = inspect.getsource(ls.advance_conversions)
        assert source.count(self.HONEST) == 1
        namespace = dict(vars(ls))
        exec(source.replace(self.HONEST, "donor = share[dst, :, node]"), namespace)
        self.honest = ls.advance_conversions
        ls.advance_conversions = namespace["advance_conversions"]
        return self

    def __exit__(self, *_):
        ls.advance_conversions = self.honest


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
    with receivers_share():
        spec, _, p, planted = gf.host_run(gf.with_groups(grouped, groups), 128)
    assert abs(gf.copies_of(spec, p, planted, "X/HX", "cell_0") - explicit_value) > 1e-3


def test_n7_the_domain_holds_on_random_networks_from_traces():
    """N7 (a proved bound, D437 Q10): random networks of two to four carriers, some at a trace, at
    and near the reactions' stage edge. Every share stays in [0, 1], each row's labels sum to its
    copies at rounding, and each label's total over the carriers is kept within the rounding
    class. Planted, the same stages at ten times the stage condition leave the domain (the
    scheme's R(z) is negative past z of about 1.6): the proof rests on that condition."""
    rng = np.random.default_rng(58)
    left = 0
    for trial in range(6):
        spec, p, state, report, start = random_half_step(rng)
        new = sl.advance_groups(start, state, *report, p, xp=np)
        for shares in (np.asarray(new.label_share), np.asarray(new.label_outside_share)):
            assert np.all(shares >= 0) and np.all(shares <= 1), trial
            assert np.all(np.abs(shares.sum(axis=1) - 1) <= ls.SHARE_ULPS * EPS), trial
        assert np.all(np.asarray(new.label_closure_relative) <= 64 * EPS), trial
        stages, arrival = report  # Planted: the stages at ten times the stage condition.
        beyond = stages._replace(forward=10.0 * stages.forward, reverse=10.0 * stages.reverse)
        planted = sl.advance_groups(start, state, beyond, arrival, p, xp=np)
        shares = np.asarray(planted.label_share)
        left += int(np.any(shares < 0) or np.any(shares > 1))
    assert left > 0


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
    carriers = []
    for n in names:  # Each carrier its own shares, so the label moves between them.
        tracer = float(rng.uniform(0.0, 1.0))
        start = {"cell_0": {"unlabelled": 1.0 - tracer, "tracer": tracer}}
        carriers.append(gf.carrier(n, 1, start))
    groups = [gf.group("X", "Xg", carriers)]
    spec = parse_spec(gf.with_groups(raw, groups))
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    (op,) = [o for o in model.operators if o.LAW_ID == gf.REACTIONS]
    control = model.CONTROL_TYPE(*(np.asarray(v)[0] for v in cs.control_values(spec, [0.0])))
    labels = model.label_owner.labels(control, p)
    from cells.operators import species_reactions as sr

    edge = sr.stage_report(state, control, p, 1e-6)["start_rate_per_s"]  # Any small dt: its rate.
    h = 0.45 / edge  # dt L = 0.9 at the start: inside the stage condition, near its edge.
    new, ok, moves, stages = op.half_step(state, h, control, p, xp=np, labels=labels, stages=True)
    assert bool(ok)
    advanced = model.label_owner.advance(state, new, moves, p, xp=np)
    return spec, p, advanced, (stages, labels[1]), state


def test_n9_both_legal_tables_follow_their_own_maps():
    """N9: P + Q <-> R + U, two carriers a side, so two legal maps, each declared. With P to R, P's
    label reaches R and never U; with P to U, the reverse; each at rounding of the scheme's closed
    form for one pair, (1 - R(z)^S)/2 (§6.3)."""
    expected = gf.scheme_pair(1.0, 1.0, 1.0, gf.H, 128)
    for table, target, other in (("PR", "R", "U"), ("PU", "U", "R")):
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


def test_a_groups_schedule_gives_its_carriers_made_copies_its_label():
    """A group's arrival schedule ({group, carrier, schedule}, §5): N3 with both carriers all
    tracer at t = 0 and B-X's made copies scheduled tracer, so over 32 half-steps no unlabelled
    copy enters and both group rows stay all tracer, to rounding. Planted, the made copies at the
    base label: B-X is diluted. Seconds and reason (D224): about 1 s, two host runs of 32
    half-steps; the only positive row of a group's schedule."""
    raw, groups = gf.n3()
    groups = copy.deepcopy(groups)
    groups[0]["carriers"][1]["initial"] = [dict(node="cell_0", shares={"tracer": 1.0})]
    arrivals = [dict(group="X", carrier="BX", schedule=[dict(time=0.0, label="tracer")])]
    world = gf.with_groups(raw, groups, arrivals=arrivals)
    spec, _, p, state = gf.host_run(world, 32)
    for row in ("X/AX", "X/BX"):
        assert gf.copies_of(spec, p, state, row, "cell_0", label=0) <= 64 * EPS
        assert gf.copies_of(spec, p, state, row, "cell_0") > 0.5

    def at_the_base(owner, start, new, moves, p, report):
        stages, arrival = report
        base = np.zeros_like(arrival)
        base[:, 0] = 1.0
        return owner.advance(start, new, moves, p, xp=np, stages=(stages, base))

    spec, _, p, planted = gf.host_run(world, 32, owner_advance=at_the_base)
    assert gf.copies_of(spec, p, planted, "X/BX", "cell_0", label=0) > 0.05


def test_one_species_at_two_positions_is_two_carriers_by_their_ids():
    """A carrier's id (§5): N4's PP as two positions, PP1 and PP2, of one copy each, PP1 alone
    labelled: P holds half of N4's frozen value (one carrier of two copies, all labelled), as the
    labels are linear in their start and the two positions alike. Planted, PP2's carries read
    through PP1's row: no longer half. Seconds and reason (D224): about 3 s, two host runs of 128
    half-steps; the only positive row of carrier ids, against a frozen value."""
    raw, _ = gf.n4()
    full = 0.63347534218183401  # N4's frozen value, the labelled copies on P.

    def case(second):
        return raw, [gf.group("Q", "Pg", [gf.carrier("PP", 1, gf.TRACED, cid="PP1"),
                                          gf.carrier("PP", 1, second, cid="PP2"),
                                          gf.carrier("P", 1)])]  # fmt: skip

    spec, _, p, state = run(case(None))
    assert [r.id for r in sl.group_rows(_declaration(spec))] == ["Q/PP1", "Q/PP2", "Q/P"]
    assert gf.copies_of(spec, p, state, "Q/P", "cell_0") == pytest.approx(
        full / 2, rel=1e-13, abs=1e-16
    )

    def through_the_first(q):
        src, dst = q.label_conversion_source, q.label_conversion_destination
        return q._replace(label_conversion_source=np.where(src == 1, 0, src),
                          label_conversion_destination=np.where(dst == 1, 0, dst))  # fmt: skip

    spec, _, p, planted = run(case(None), on_layout=through_the_first)
    assert abs(gf.copies_of(spec, p, planted, "Q/P", "cell_0") - full / 2) > 1e-2


def _declaration(spec):
    (owner,) = [d for o, d, _ in cs.entries(spec) if o.LABEL_OWNER]
    return owner


def test_a_definition_with_a_declared_map_and_a_groups_schedule_round_trips():
    """to_dict (§5): N9's declared table ("PU") and a group's schedule round-trip through the
    definition: parsed again, the same dictionary and the same fingerprint, holding the map and
    the schedule as declared. Seconds and reason (D224): 0.2 s, parses only; the only check that
    both survive to_dict."""
    raw, groups = gf.n9("PU")
    schedule = [dict(time=0.0, label="unlabelled"), dict(time=0.5, label="tracer")]
    world = gf.with_groups(raw, groups, arrivals=[dict(group="Z", carrier="U", schedule=schedule)])
    spec = parse_spec(world)
    again = parse_spec(spec.to_dict())
    assert again.to_dict() == spec.to_dict() and again.fingerprint == spec.fingerprint
    out = spec.to_dict()
    (owner,) = [o for o in out["model"]["operators"] if o["law"] == gf.LAW]
    assert owner["groups"][0]["conversions"] == [
        dict(reaction="pair", pairs=[["P", "U", 1], ["Q", "R", 1]])
    ]
    assert dict(group="Z", carrier="U", schedule=schedule) in out["experiment"]["label_arrivals"]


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
    plain_raw["experiment"].pop("label_arrivals")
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


def test_a_resume_from_a_written_snapshot_continues_the_group_rows_bit_for_bit():
    """A restart (§7.2): 4 half-steps, their checkpoint written and loaded, and 4 more from the
    loaded state and layout equal 8 uninterrupted half-steps in every field, bit for bit (the
    snapshot carries label_share and the layout's group arrays). Planted, the group rows reset to
    the base at the resume: the comparison catches it. Host only; no compiled resume with groups
    is run (the compiled resume of labels, without groups, is
    tests/unit/test_neutral_labels_resume.py's). Seconds and reason (D224): about 5 s, four short
    host runs and a snapshot written and read; the only check that a snapshot carries the group
    rows."""
    import tempfile

    from cells.execution.runner import Checkpoint
    from cells.records.io import load_snapshot, write_snapshot

    raw, groups = gf.example()
    world = gf.with_groups(raw, groups)
    *_, whole = gf.host_run(world, 8)
    spec, _, p, half = gf.host_run(world, 4)
    with tempfile.TemporaryDirectory() as folder:
        write_snapshot(Path(folder) / "c", spec, Checkpoint(half, p, 2 * spec.execution.dt, 2, 0))
        loaded = load_snapshot(Path(folder) / "c").checkpoint

    def resumed(state):
        return gf.host_run(world, 4, start=(state, loaded.layout), first=4)[3]

    same = resumed(loaded.state)
    for name in type(whole)._fields:
        assert np.asarray(getattr(same, name)).tobytes() == np.asarray(
            getattr(whole, name)).tobytes(), name  # fmt: skip
    first = p.label_rows.shape[0] - p.label_group_copies.shape[0]
    reset = np.array(loaded.state.label_share, copy=True)
    reset[first:, 0, :], reset[first:, 1:, :] = 1.0, 0.0
    planted = resumed(loaded.state._replace(label_share=reset))
    assert np.asarray(planted.label_share).tobytes() != np.asarray(whole.label_share).tobytes()
    assert abs(gf.copies_of(spec, p, planted, "X/HX", "cell_0")
               - gf.copies_of(spec, p, whole, "X/HX", "cell_0")) > 1e-3  # fmt: skip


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
    buffer = gf.node_buffer(raw, "ecs_0")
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
    assert abs(np.asarray(planted.label_outside_share)[names.index("X/GX"), 1, k] - 0.1875) > 1e-3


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
    groups[0]["conversions"][0]["pairs"] = [["R", "P", 1], ["Q", "U", 1]]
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
def test_each_partner_beside_groups_parses_and_binds_its_map(partner):
    """Each admitted partner beside groups (D327, D437): the composition parses and binds, its group
    rows follow the species' own on the labelled axis, each carrying its carrier's species row,
    and the map is bound, every carry on a reactions route at an active node. Their host steps,
    four valid steps of the composite each with the host's checks on its rows, are the D327
    probe's (validation/labels/d327_groups.py), and the router's report is N8's row above."""
    spec = parse_spec(gf.partner_world(partner))
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    (owner,) = [d for o, d, _ in cs.entries(spec) if o.LABEL_OWNER]
    rows = sl.labelled_rows(sl.derived(spec, owner)[0])
    ids = list(spec.model.species_ids)
    assert [ids[k] for k in np.asarray(p.label_rows)] == [r.species for r in rows]
    groups = [r for r in rows if r.group is not None]
    assert np.asarray(p.label_group_copies).tolist() == [float(r.copies) for r in groups]
    entries = np.asarray(p.label_conversion_route).shape[0]
    assert entries > 0 and np.all(np.asarray(p.label_conversion_count) > 0)
    nodes = np.concatenate((np.asarray(p.active), np.asarray(p.outside_active)))
    assert np.all(nodes[np.asarray(p.label_conversion_node)])
    assert np.asarray(state.label_share).shape[0] == len(rows)


@pytest.mark.parametrize("partner", ["turnover", "exchange", "replacement"])
def test_each_partners_own_seam_keeps_the_group_rows_closed_and_a_partition(partner, monkeypatch):
    """D437 ruling 6 at the partner's own seam, a regression row (host, one operator, nothing
    compiled). Beside groups, 20 of the partner's half-steps run through the composite's label seam
    (_half_step): turnover's H-X made in the cell, or exchange's G-X exported to ecs_0, with X's
    G-X labelled in the cell alone. Replacement@1's event at 2/64 s runs through advance_event.
    Each keeps the closure diagnostic within 1e-12 (the D327 probe's CLOSURE) and every row's
    shares a partition. Turnover's made H-X joins its arrival label, the base; the export carries
    the cell's tracer to ecs_0; the replaced cell's group rows take the newcomer's label, the base.
    Planted, the owner's updates leave the group rows' shares as they were, as a seam that skipped
    them would: each case fails. Seconds and reason (D224): about 1 s for the three with their
    plants (0.47 s without them, measured quietly). A later change at one of these seams would
    break the group rows there, and otherwise only D327's probe steps them, at landing."""
    seam_holds(partner)
    for name in ("advance", "advance_event"):
        real = getattr(sl.NeutralArrivalLabels, name)
        monkeypatch.setattr(sl.NeutralArrivalLabels, name, groups_left_as_they_were(real, name))
    with pytest.raises(AssertionError):
        seam_holds(partner)


def seam_holds(partner):
    """The seam row's world, steps and checks (assertions)."""
    raw = gf.partner_world(partner)
    if partner == "exchange":  # X's G-X labelled in the cell alone, so the export carries it.
        (block,) = [o for o in raw["model"]["operators"] if o["law"] == gf.LAW]
        block["groups"][0]["carriers"][0]["initial"] = [
            dict(node="cell_0", shares={"tracer": 1.0})
        ]
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    owner = model.label_owner
    tracer = gf.copies_of(spec, p, state, "X/HX", "cell_0")
    if partner == "replacement":
        (op,) = [o for o in model.events if o in model.label_events]
        values = cs.control_values(spec, [2 / 64])
        control = model.CONTROL_TYPE(*(np.asarray(v)[0] for v in values))
        new, ok, report = op.event(state, control, p, xp=np, labels=owner.rows(p))
        assert bool(ok) and np.asarray(report).any()
        state = owner.advance_event(state, new, report, control, p, xp=np,
                                    kind=model.label_event_kinds[op],
                                    pool=model.label_pools.get(op))  # fmt: skip
    else:
        law = gf.TURNOVER if partner == "turnover" else gf.EXCHANGE
        (op,) = [o for o in model.operators if o.LAW_ID == law]
        assert op in model.label_reporters
        values = cs.control_values(spec, [0.0])
        control = model.CONTROL_TYPE(*(np.asarray(v)[0] for v in values))
        for _ in range(20):
            state, ok = model._half_step(op, state, gf.H, control, p, xp=np)
            assert bool(ok)
    assert np.asarray(state.label_closure_relative).max() <= 1e-12
    assert bool(sl.labels_domain_valid(state, p, xp=np))
    for shares in (np.asarray(state.label_share), np.asarray(state.label_outside_share)):
        assert np.all(shares >= 0) and np.abs(shares.sum(axis=1) - 1).max() <= 64 * EPS
    if partner == "turnover":
        after = gf.copies_of(spec, p, state, "X/HX", "cell_0")
        made = gf.copies_of(spec, p, state, "X/HX", "cell_0", label=0) + after
        assert after == pytest.approx(tracer, rel=1e-12) and made > 1.01  # Made at the base.
    if partner == "exchange":
        assert gf.copies_of(spec, p, state, "X/GX", "ecs_0") > 0.01  # The cell's tracer arrived.
    if partner == "replacement":
        first = p.label_rows.shape[0] - p.label_group_copies.shape[0]
        assert np.asarray(state.label_share)[first:, :, 0].tolist() == [[1.0, 0.0]] * (
            p.label_group_copies.shape[0])  # fmt: skip


def groups_left_as_they_were(real, name):
    """Plant: the owner's update `name` (advance or advance_event) with the group rows' shares
    put back as they were before it."""

    def planted(self, start, end, *args, **kwargs):
        out = real(self, start, end, *args, **kwargs)
        p = args[2] if name == "advance_event" else args[1]
        first = p.label_rows.shape[0] - p.label_group_copies.shape[0]
        share = np.array(out.label_share, copy=True)
        outside = np.array(out.label_outside_share, copy=True)
        share[first:] = np.asarray(start.label_share)[first:]
        outside[first:] = np.asarray(start.label_outside_share)[first:]
        return out._replace(label_share=share, label_outside_share=outside)

    return planted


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


@pytest.mark.parametrize("option", ["X2", "batch"])
def test_x2_and_a_batch_beside_groups_are_refused_by_name_from_real_definitions(option):
    """D437 from real definitions (the row above calls the owner itself). FR-58's example with
    execution.energy_check (X2) parses, then is refused by name at binding (initial_values), before
    any step. As one world of a batch it is refused by name at parse_batch, by the owner's batch
    signature. Nothing is compiled. The projective mode and fine windows never reach groups'
    refusal from a definition, since their own admission rules refuse first (the note's §17.2 item
    3).
    Seconds and reason (D224): 0.2 s for the two, measured quietly: parses and one bind. The
    option refusals were otherwise tested only through the owner's own calls."""
    import re

    from validation.rotary_load import d327_probe as rotary

    raw, groups = gf.example(nodes=gf.BOTH, end=4 / 64)
    world = gf.with_groups(raw, groups)
    if option == "X2":
        world["execution"].update(energy_check=copy.deepcopy(rotary.X2))
        spec = parse_spec(world)
        words = re.escape("execution.energy_check (X2, D224) beside ") + ".*" + sl.GROUP_OPTION
        with pytest.raises(ConfigError, match=words):
            get_model(spec.model).initial_values(spec)
        return
    from cells.execution import batch

    data = dict(
        schema_version=1, kind="independent_worlds",
        worlds=[dict(world_id=1, simulation=parse_spec(world).to_dict())],
        execution=dict(mapping="lax_map", max_worlds=1, max_padded_steps=10**6,
                       max_working_bytes=2**33),
    )  # fmt: skip
    with pytest.raises(ConfigError, match="a batch of worlds .* beside groups: " + sl.GROUP_OPTION):
        batch.parse_batch(data)


# ------------------------------------------------------------------ the one accessor


ROWS_READERS = {  # Functions that read declaration.species for its species rows alone, each why.
    "labelled_rows": "builds the rows: species rows first",
    "species_names": "the accessor's species list: species rows' and then carriers'",
    "derived": "amendment G's producers: species rows only",
    "_species_to_dict": "writes the species rows",
    "labels_to_dict": "the types check",
    "cycle_carriers": "option (b)'s carriers that are not also species rows",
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


# ------------------------------------------------------------------ option (b): K4 at array level

# §16.5's five steady cases and a slow carry, at array level with nothing registered (the lead's
# ruling 3 (a), 30 November 2026): copies n, one-way rates {(i, j): r}, sinks {i: r}, a held
# bath's inflow {i: r}, labelled copies at t = 0, and the frozen values at t = 1 s from 60-digit
# references (fr58-plan-20261129/l2a/reference_b.out): K4 at 64 and 128 steps, and the analytic
# curve.
K4_CASES = {
    "i": ([1, 3], {(0, 1): 1.5, (1, 0): 1.5}, {}, {}, [1, 0],
          [0.35149526694841646365, 0.64850473305158353635],
          [0.35149991361796673516, 0.64850008638203326484],
          [0.35150146242745951892, 0.64849853757254048108]),
    "ii": ([1, 2, 4], {(0, 1): 1.25, (1, 0): 0.25, (1, 2): 1.25, (2, 1): 0.25, (2, 0): 1.25,
                       (0, 2): 0.25}, {}, {}, [1, 0, 0],
           [0.27532167010292977747, 0.44434794360267119910, 0.28033038629439902343],
           [0.27532400894818395980, 0.44434150414581345605, 0.28033448690600258416],
           [0.27532478855874926014, 0.44433935771091626330, 0.28033585373033447656]),
    "iii": ([1, 2, 1], {(0, 1): 1.0, (1, 0): 1.0, (1, 2): 0.5, (2, 1): 0.5}, {}, {}, [1, 0, 0],
            [0.47354361202339398910, 0.46404624514225395896, 0.06241014283435205194],
            [0.47354636681155216419, 0.46404221895349806425, 0.06241141423494977156],
            [0.47354728503433814869, 0.46404087694468101169, 0.06241183802098083962]),
    "iv": ([2, 1], {(0, 1): 2.0, (1, 0): 2.0}, {}, {}, [2, 0],
           [1.36651660825470968743, 0.63348339174529031257],
           [1.36652268636508860133, 0.63347731363491139867],
           [1.36652471224524262865, 0.63347528775475737135]),
    "v": ([1, 3], {(0, 1): 1.5, (1, 0): 1.5}, {1: 0.5}, {1: 0.5}, [1, 0],
          [0.34341101997413108840, 0.58954770171874920668],
          [0.34341508667243058292, 0.58954212747378381939],
          [0.34341644215605273320, 0.58954026948052846241]),
    # A slow carry (IA2's F1): (i)'s pools at 1e-12 fmol/s each way, u = 1.6e-14 a step at
    # 1/64 s. Solving u from the stored amounts missed the carry by 1.2 % at 64 steps and 1.9 % at
    # 128 (fr58-l2-build-20261130/ia2fix/teeth_slow.py). Values from reference_b.py's own
    # k4_matrix and expm at 60 digits.
    "slow": ([1, 3], {(0, 1): 1e-12, (1, 0): 1e-12}, {}, {}, [1, 0],
             [0.999999999999, 9.9999999999933333333333e-13],
             [0.999999999999, 9.9999999999933333333333e-13],
             [0.999999999999, 9.9999999999933333333333e-13]),
}  # fmt: skip


def k4_run(case, steps, plant=None):
    """The tracer's copies at t = 1 s from `steps` K4 steps of label_shares.advance_sites_k4 at
    a steady state (n0 = n1), with a plant at its seam (§16.6), or K2 (plant "k2")."""
    n, rates, sinks, sources, x0 = case[:5]
    count, h = len(n), 1.0 / steps
    n = np.asarray(n, dtype=float)
    pairs = list(rates)
    src = np.array([i for i, _ in pairs])
    dst = np.array([j for _, j in pairs])
    amount = np.array([rates[e] for e in pairs]) * h
    if plant == "net_reader":  # P1: only the net moves, each way.
        back = np.array([rates.get((j, i), 0.0) for i, j in pairs]) * h
        amount = np.maximum(amount - back, 0.0)
    elif plant == "halved":  # P2: J+ and J- both halved, the absolute one-way-rate plant.
        amount = 0.5 * amount
    elif plant == "backward_dropped":  # P3: J- dropped.
        amount = np.where(np.arange(len(pairs)) % 2 == 1, 0.0, amount)
    elif plant == "swapped":  # P4: J+ and J- swapped.
        src, dst = dst, src
    elif plant == "destination":  # P9: the cross-node destination read at the donor's node.
        src, dst = src.copy(), dst.copy()
        dst[0], src[1] = 2, 2
    sink = np.array([sinks.get(i, 0.0) for i in range(count)]) * h
    fixed = np.zeros((count, 2))
    for i, r in sources.items():  # A held bath's inflow at the base (P10: at the tracer's).
        fixed[i, 1 if plant == "bath_labelled" else 0] = r * h
    tracer = np.asarray(x0, dtype=float) / n
    shares = np.stack([1.0 - tracer, tracer], axis=1)
    present = np.ones((count, 2), dtype=bool)
    for _ in range(steps):
        if plant == "k2":  # P6: today's site kernel, the sites as one row's nodes.
            transfers = ((amount[None, :], src, dst),)
            shares = ls.advance_transfers(
                shares.T[None], n[None], n[None], transfers, present[:1], np.zeros(count, bool),
                xp=np,
            )[0].T  # fmt: skip
            continue
        new, arrived, _ = ls.advance_sites_k4(
            shares, n, n, amount, src, dst, fixed, sink, present, xp=np
        )
        if plant == "receiver_shares":  # P5: arrivals at the receiver's shares.
            u = ls.survival_exponent(n, n, arrived, xp=np)
            by_edges = np.bincount(dst, weights=amount, minlength=count)
            x = n[:, None] * shares * np.exp(-u)[:, None] + (
                by_edges[:, None] * shares + fixed) * ls.phi(u, xp=np)[:, None]  # fmt: skip
            new = np.where((arrived > 0)[:, None], x / x.sum(axis=1)[:, None], shares)
        shares = new
    return n * shares[:, 1]


def k4_departure(case, x):
    frozen = np.asarray(K4_CASES[case][5])
    return float(np.max(np.abs(x - frozen) / np.abs(frozen)))


@pytest.mark.parametrize("case", list(K4_CASES))
def test_k4_meets_the_frozen_values_of_the_five_steady_cases_at_second_order(case):
    """§16.5 (claims 2, 3 and 5 of IA2's list): K4 at 64 and 128 steps meets the frozen K4 rows at
    rel 1e-12 element by element, its error against the analytic curve falls 3.6 to 4.4 times per
    halving, and each label's total stays where the sinks leave it (exact at rounding). The slow
    case (IA2's F1) moves 1e-12 copies, so it holds them at rel 1e-12 too: K4 with u from the
    stored amounts missed by 1.2 %. At array level, nothing registered (the lead's ruling 3 (a)).
    Seconds and reason (D224): about 0.3 s each; the kernel's claims, which no world reaches
    whole."""
    rows = K4_CASES[case]
    x64, x128 = k4_run(rows, 64), k4_run(rows, 128)
    assert x64 == pytest.approx(rows[5], rel=1e-12, abs=0.0)
    assert x128 == pytest.approx(rows[6], rel=1e-12, abs=0.0)
    analytic = np.asarray(rows[7])
    error = np.max(np.abs(x128 - analytic))
    if error > 1e-13 * np.max(np.abs(analytic)):  # The slow case's lies below float resolution.
        ratio = np.max(np.abs(x64 - analytic)) / error
        assert 3.6 <= ratio <= 4.4, ratio
    if not rows[2]:  # No sink: the tracer's total is the start's, at rounding.
        assert abs(x64.sum() - sum(rows[4])) <= 64 * 64 * EPS * sum(rows[0])


@pytest.mark.parametrize(("plant", "case"), [
    ("net_reader", "i"), ("halved", "i"), ("backward_dropped", "i"), ("swapped", "ii"),
    ("receiver_shares", "ii"), ("k2", "i"), ("destination", "iii"), ("bath_labelled", "v"),
])  # fmt: skip
def test_each_kernel_seam_plant_misses_the_frozen_values(plant, case):
    """§16.6's P1 to P6, P9 and P10 at the kernel's seams: each departs from its case's frozen K4
    values by far more than their rel 1e-12. P6 (K2) departs by about 2e-5 at 1/64 s. Seconds and
    reason (D224): about 0.1 s each; each shows its check can fail (D430, D432)."""
    assert k4_departure(case, k4_run(K4_CASES[case], 64, plant)) > 1e-6


def test_p8_copies_read_as_one_misses_the_frozen_value():
    """§16.6's P8 on (iv): PP read with one copy a molecule, so one copy a cycle, departs from
    (iv)'s frozen K4 values. Seconds and reason (D224): 0.1 s; the copies' plant."""
    wrong = ([1, 1], {(0, 1): 1.0, (1, 0): 1.0}, {}, {}, [1, 0])
    assert k4_departure("iv", k4_run(wrong, 64)) > 1e-2


def random_graph(rng):
    """A random site graph from traces at the step's edge (§16.3's Part C): 2 to 8 sites, three
    labels, pools 1e-12 to 10 fmol, each donor losing up to 50 times its amount over the step, its
    closure exact by construction; None where a row would not stay positive."""
    count = int(rng.integers(2, 9))
    n0 = 10.0 ** rng.uniform(-12, 1, count)
    edges = [(i, j) for i in range(count) for j in range(count) if i != j and rng.random() < 0.4]
    if not edges:
        return None
    src = np.array([i for i, _ in edges])
    dst = np.array([j for _, j in edges])
    amount = n0[src] * 10.0 ** rng.uniform(-3, np.log10(50), len(edges))
    n1 = n0 + np.bincount(dst, weights=amount, minlength=count)
    n1 = n1 - np.bincount(src, weights=amount, minlength=count)
    if np.any(n1 <= 0):
        return None
    shares = rng.dirichlet(np.ones(3), count)
    return n0, n1, amount, src, dst, shares


def explicit_carry(shares, n0, amount, src, dst):
    """§16.6's P7: an explicit carry at each donor's start shares (the copies by label after it)."""
    x = n0[:, None] * shares
    moved = amount[:, None] * shares[src]
    np.add.at(x, dst, moved)
    np.add.at(x, src, -moved)
    return x


def test_k4_stays_in_its_domain_and_keeps_each_total_on_random_graphs_where_a_carry_goes_negative():
    """§16.2's proved bound (D437 ruling 10) and claim 4: on random site graphs from traces at the
    step's edge, K4's shares stay in [0, 1] and sum to 1 within SHARE_ULPS, and each label's total
    is the start's within the stated bound, (2S + 16) eps sum(N0 + I + O) plus the closure's
    residual. Planted (P7), the explicit donor-start carry goes negative on some. A donor every
    copy leaves passes all its labels on (IA2's F9). Seconds and reason (D224): about 1 s, 600
    draws; the domain claim, a proved inequality with its row."""
    rng = np.random.default_rng(58)
    negative, tried = 0, 0
    for _ in range(600):
        graph = random_graph(rng)
        if graph is None:
            continue
        tried += 1
        n0, n1, amount, src, dst, shares = graph
        count = n0.size
        new, arrived, lost = ls.advance_sites_k4(
            shares, n0, n1, amount, src, dst, np.zeros((count, 3)), np.zeros(count),
            np.ones((count, 3), dtype=bool), xp=np,
        )  # fmt: skip
        assert np.all(new >= 0) and np.all(new <= 1)
        assert np.abs(new.sum(axis=1) - 1).max() <= ls.SHARE_ULPS * EPS
        closure = np.abs(n1 - (n0 + arrived - lost)).sum()
        bound = (2 * count + 16) * EPS * (n0 + arrived + lost).sum() + closure
        totals = (n1[:, None] * new).sum(axis=0) - (n0[:, None] * shares).sum(axis=0)
        assert np.abs(totals).max() <= bound, (np.abs(totals).max(), bound)
        negative += bool(explicit_carry(shares, n0, amount, src, dst).min() < 0)
    assert tried >= 100 and negative > 0, (tried, negative)
    # IA2's F9: a donor every copy leaves passes all its labels on.
    new, _, _ = ls.advance_sites_k4(
        np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([1.0, 3.0]), np.array([0.0, 4.0]),
        np.array([1.0]), np.array([0]), np.array([1]), np.zeros((2, 2)), np.zeros(2),
        np.ones((2, 2), dtype=bool), xp=np,
    )  # fmt: skip
    assert 4.0 * new[1, 1] == pytest.approx(1.0, rel=1e-15)


# ------------------------------------------------------------------ option (b): the engine's seams


@pytest.fixture(scope="module")
def bodies():
    """host_p_world's three bodies, bound once (validation/labels/cycle_fixtures.py)."""
    spec = parse_spec(cf.bodies_world(steps=1))
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    return spec, model, state, p


def cycled(bodies, f, g, *, crossing=0.0, backward=0.0, reported=True, on_layout=None):
    """One hand-built inner step through the owner's advance_inner (ruling 3 (a)): c1's forward
    cycles f and c4's g (fmol of cycles) as the kind's CycleConversions, and the bodies' amounts
    moved by them; NADH crossing from the cell to the lumen, and reduced cytochrome c from the
    lumen to the cell by 4 g, as much as c4 converts; c1's backward cycles `backward`, NAD back to
    NADH and QH2 to Q, in the report unless `reported` is False (the plant: the backward cycles
    dropped); (spec, layout, the state after it)."""
    from cells.registry.kind_registry import CycleConversions

    spec, model, state, p = bodies
    if on_layout is not None:
        p = on_layout(p)
    ids = list(spec.model.species_ids)
    (decl,) = [d for k, d in spec.model.kinds if k == "cells.kind.transporter@1"]
    pops = [t.id for t in decl]
    lumen = [c.id for c in spec.model.extracellular].index("lumen_0")
    ci = np.array(state.amount_increment, copy=True)
    co = np.array(state.extracellular_amount_increment, copy=True)
    for name, change in (("NADH", -f + backward - crossing), ("NAD", f - backward),
                         ("Q", -f + backward), ("QH2", f - backward)):
        ci[ids.index(name), 0] += change
    co[ids.index("NADH"), lumen] += crossing
    co[ids.index("cytc_red"), lumen] -= 8 * g  # 4 g converted, 4 g crossing to the cell.
    ci[ids.index("cytc_red"), 0] += 4 * g
    co[ids.index("cytc_ox"), lumen] += 4 * g
    end = state._replace(amount_increment=ci, extracellular_amount_increment=co)
    forward = np.zeros(np.asarray(state.cycle_count).shape)
    forward[0, pops.index("c1")], forward[0, pops.index("c4")] = f, g
    rows = [r.id for r in sl.labelled_rows(_declaration(spec))]
    at_lumen = spec.execution.capacity + lumen
    amount = np.zeros((len(rows), 2))
    amount[rows.index("nad/NADH"), 0] = crossing
    amount[rows.index("cytc/cytc_red"), 1] = 4 * g
    transfers = ((amount, np.array([0, at_lumen]), np.array([at_lumen, 0])),)
    back = np.zeros_like(forward)
    if reported:
        back[0, pops.index("c1")] = backward
    cycles = (CycleConversions(forward, back),)
    new = model.label_owner.advance_inner(state, end, transfers, p, xp=np, cycles=cycles)
    return spec, p, new


def two_site_carry(n_a, n_b, f, b):
    """K4's closed form for one step of a two-site exchange with every copy on A a tracer: A's f
    to B and B's b back, each site's u from its losses with the exact closure, N1 = N0 + I - O
    (§16.2 and §18.2 item 5), at 40 digits. The tracer reaching B is phi(u_B) D_A, with
    D_A = N_A (1 - e^-u_A) / (1 - (1 - phi(u_A)) (1 - phi(u_B)))."""
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 40
        one = Decimal(1)

        def phi(u):
            return one if u == 0 else (one - (-u).exp()) / u

        def exponent(n0, inflow, lost):  # lost = n0 (1 - e^-u) + inflow (1 - phi(u)), rising in u.
            def short(u):
                return n0 * (one - (-u).exp()) + inflow * (one - phi(u)) < lost

            lo, hi = Decimal(0), one
            while short(hi):
                hi *= 2
            for _ in range(160):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if short(mid) else (lo, mid)
            return (lo + hi) / 2

        na, nb, f, b = (Decimal(x) for x in (n_a, n_b, f, b))
        ua, ub = exponent(na, b, f), exponent(nb, f, b)
        d_a = na * (one - (-ua).exp()) / (one - (one - phi(ua)) * (one - phi(ub)))
        return float(phi(ub) * d_a)


def test_the_owners_cycle_map_carries_each_bodys_copies_by_the_kinds_report(bodies):
    """Option (b)'s engine seam on the host (the lead's ruling 3 (a)): hand-built CycleConversions
    through the owner's advance_inner on host_p_world's three bodies. One step of one carry from
    an all-tracer donor moves exactly its copies:
    - c1's forward cycles f put f tracer copies on NAD and on QH2;
    - c4's g put 4 g on oxidised cytochrome c at the lumen, beside reduced cytochrome c's crossing
      of 4 g to the cell, so the donor's departures split by the counts;
    - NADH's crossing to the lumen puts its copies there, in the same solve.
    The closure stays at rounding and the shares a partition. Planted at the layout's seams, the
    map transposed leaves NAD unlabelled, and counts read as 1 give oxidised cytochrome c about
    a fifth of the donor's 8 g, not a half.
    With c1's backward cycles b as well (J- > 0), each donor takes an inflow and its tracer crosses
    back within the step. K4 meets its closed form with u from the exact closure, N1 = N0 + I - O
    (two_site_carry, 40 digits), and each body keeps its tracer, at rel 1e-12 with abs 0. Planted,
    the backward cycles dropped from the report break both, and the closure.
    Seconds and reason (D224): about 3 s, one parse and bind, of which the backward case is 0.03 s
    (IA2, on L2's head: the seam fed no backward cycles); the report-and-map path, which no kernel
    row reaches."""
    f, g, crossing = 1e-3, 1e-4, 1e-3
    spec, p, new = cycled(bodies, f, g, crossing=crossing)
    assert gf.copies_of(spec, p, new, "nad/NAD", "cell_0") == pytest.approx(f, rel=1e-12)
    assert gf.copies_of(spec, p, new, "q/QH2", "cell_0") == pytest.approx(f, rel=1e-12)
    assert gf.copies_of(spec, p, new, "cytc/cytc_ox", "lumen_0") == pytest.approx(4 * g, rel=1e-12)
    assert gf.copies_of(spec, p, new, "nad/NADH", "lumen_0") == pytest.approx(crossing, rel=1e-12)
    assert np.asarray(new.label_closure_relative).max() <= 64 * EPS
    for shares in (np.asarray(new.label_share), np.asarray(new.label_outside_share)):
        assert np.all(shares >= 0) and np.abs(shares.sum(axis=1) - 1).max() <= 64 * EPS

    def transposed(q):
        return q._replace(label_cycle_source=q.label_cycle_destination,
                          label_cycle_destination=q.label_cycle_source)  # fmt: skip

    spec, p, planted = cycled(bodies, f, g, on_layout=transposed)
    assert gf.copies_of(spec, p, planted, "nad/NAD", "cell_0") < 1e-3 * f

    def as_one(q):
        return q._replace(label_cycle_count=np.ones_like(q.label_cycle_count))

    spec, p, planted = cycled(bodies, f, g, on_layout=as_one)
    ox = gf.copies_of(spec, p, planted, "cytc/cytc_ox", "lumen_0")
    assert abs(ox - 4 * g) > 2 * g  # About 1.6 g: a fifth of the donor's 8 g, not a half.

    # c1's backward cycles too (J- > 0; IA2, on L2's head): each body's donor takes an inflow and
    # its tracer crosses back within the step, the path F1's fix changed.
    b = 4e-4
    spec, p, new = cycled(bodies, f, 0.0, backward=b)
    state, ids = bodies[2], list(spec.model.species_ids)
    cell = [c.id for c in spec.model.cells].index("cell_0")

    def start(species):
        s = ids.index(species)
        return float(p.amount_reference[s, cell] + state.amount_increment[s, cell])

    expected = {}
    for gid, donor, receiver in (("nad", "NADH", "NAD"), ("q", "Q", "QH2")):
        expected[gid] = two_site_carry(start(donor), start(receiver), f, b)
        moved = gf.copies_of(spec, p, new, f"{gid}/{receiver}", "cell_0")
        kept = gf.copies_of(spec, p, new, f"{gid}/{donor}", "cell_0")
        assert moved == pytest.approx(expected[gid], rel=1e-12, abs=0.0), gid
        assert moved + kept == pytest.approx(start(donor), rel=1e-12, abs=0.0), gid
    assert np.asarray(new.label_closure_relative).max() <= 64 * EPS
    # Planted, the backward cycles dropped from the report: each donor reads its inflow as its own
    # tracer, so the body's tracer grows by about b over the donor's pool (6.4e-5 and 1.4e-4), and
    # the closure leaves rounding (6.8e-5). The moved copies miss their closed form by only 4e-9
    # and 2e-8, still past rel 1e-12: each body's two pools are equal, so the leading terms cancel.
    spec, p, planted = cycled(bodies, f, 0.0, backward=b, reported=False)
    assert np.asarray(planted.label_closure_relative).max() > 1e-6
    for gid, donor, receiver in (("nad", "NADH", "NAD"), ("q", "Q", "QH2")):
        moved = gf.copies_of(spec, p, planted, f"{gid}/{receiver}", "cell_0")
        kept = gf.copies_of(spec, p, planted, f"{gid}/{donor}", "cell_0")
        assert moved != pytest.approx(expected[gid], rel=1e-12, abs=0.0), gid
        assert (moved + kept) / start(donor) - 1 == pytest.approx(b / start(donor), rel=0.01), gid


def body(gid, *species, start="cell_0", copies=None, **kw):
    """A group of the light or full world: its carriers, the first all tracer at `start`."""
    copies = copies or [1] * len(species)
    carriers = [cf.carrier(s, [start] if k == 0 else [], copies=c)
                for k, (s, c) in enumerate(zip(species, copies, strict=True))]  # fmt: skip
    return cf.group(gid, carriers, **kw)


CYCLE_REFUSALS = {  # name: (the world, its groups, the refusal's words)
    "no statement": ("light", [body("nad", "NADH", "NAD", cycles=None)],
                     'may state "cycles": "complete"'),
    "a statement other than complete": ("light", [body("nad", "NADH", "NAD", cycles="partial")],
                                        'cycles is "complete"'),
    "a cycle map without the statement": (
        "light", [body("nad", "NADH", "NAD", cycles=None, conversions=[
            dict(population="c1", mode="oxidation", pairs=[["NADH", "NAD", 1]])])],
        'needs its "cycles": "complete"'),
    "a declared map resolved by rule": (
        "light", [body("nad", "NADH", "NAD", conversions=[
            dict(population="c1", mode="oxidation", pairs=[["NADH", "NAD", 1]])])],
        "resolved by rule"),
    "two legal maps undeclared": ("light", [body("e", "NADH", "Q", "NAD", "QH2")],
                                  "two or more legal maps"),
    "a map naming an unlisted mode": (
        "light", [body("nad", "NADH", "NAD", conversions=[
            dict(population="c9", mode="oxidation", pairs=[["NADH", "NAD", 1]])])],
        "which no kind lists"),
    "a carrier nothing converts": ("light", [body("nad", "NADH", "NAD", "K")],
                                   "which no cycle mode converts"),
    "an unbalanced mode": ("light", [body("e", "cytc_red", "O2", start="lumen_0", copies=[1, 4])],
                           "not complete cycles of its carriers"),
    "unequal crossing counts": ("light species H", [body("nad", "NADH", "NAD")],
                                "unequal counts at the two ends"),
    "a carrier nothing converts, with unequal counts": ("light", [body("h", "NADH", "NAD", "H")],
                                                        "which no cycle mode converts"),
    "two converting kinds across groups": (
        "two kinds", [body("nad", "NADH", "NAD"), body("cytc", "cytc_red", "cytc_ox",
                                                       start="lumen_0")],
        "converted by more than one kind"),
    "a cross-node map": ("c3", [body("e", "QH2", "cytc_red", copies=[2, 1])], "a cross-node map"),
    "a held carrier": ("full", [body("s", "S_red", "S_ox")], "a held row"),
    "a closure's row": ("full", [body("a", "ADP", "ATP", "AMP", start="lumen_0")], "closure"),
}  # fmt: skip


@pytest.mark.parametrize("name", list(CYCLE_REFUSALS))
def test_each_option_b_refusal_is_by_name_at_the_definition(name, monkeypatch):
    """§16.4's refusals and the lead's rulings (P11 to P13 of §16.6): each malformed complete-cycle
    group is refused by name when its definition is checked, on the cheapest world that reaches
    the refusal. The light world (host_p_world without its closure, c1 and c4) parses but never
    steps; c3, dh and the closure's rows need the full world. H's unequal counts reach the
    transporter's own refusal on a species row beside a valid group (IA2's F2): as a carrier, the
    map's coverage refuses it first. Two converting kinds across groups (IA2's F5) are planted, a
    copy of the transporter listing c4's conversions and the transporter c1's. Seconds and reason
    (D224): about 0.1 to 2 s each, parses only; one row per refusal."""
    where, groups, words = CYCLE_REFUSALS[name]
    if where == "two kinds":
        import dataclasses

        real = sl.kind_registry.declared_kinds

        def split(declared):
            for kind_id, kind, d in real(declared):
                if kind.label_conversions is None:
                    yield kind_id, kind, d
                    continue
                for planted, keep in ((kind_id, "c1"), ("planted.kind.transporter_copy@1", "c4")):
                    listing = tuple(e for e in kind.label_conversions(d) if e[0] == keep)
                    yield planted, dataclasses.replace(
                        kind, label_conversions=lambda _, listing=listing: listing), d

        monkeypatch.setattr(sl.kind_registry, "declared_kinds", split)
        where = "light"
    if where == "light species H":
        world = cf.light_world(groups)
        (owner,) = [o for o in world["model"]["operators"] if o["law"] == cf.LAW]
        owner["species"] = [dict(id="H", labels=list(cf.LABELS),
                                 initial=[dict(node="cell_0", shares={"tracer": 1.0})])]
    elif where == "light":
        world = cf.light_world(groups)
    elif where == "c3":
        world = cf.bodies_world(steps=1, groups=groups, one_way=False,
                                laws={"c3": cf.mt.ALL["c3"]})  # fmt: skip
    else:
        world = cf.bodies_world(steps=1, groups=groups, one_way=False)
    with pytest.raises(ConfigError, match=words.replace("(", r"\(").replace(")", r"\)")):
        spec = parse_spec(world)
        get_model(spec.model).initial_values(spec)


def test_k4s_sites_are_capped_by_name():
    """The lead's ruling 2: K4's sites (rows times nodes not held) above K4_MAX_SITES are refused
    by name at the definition. Seconds and reason (D224): under 0.1 s, no world; the cap."""
    from types import SimpleNamespace

    spec = SimpleNamespace(
        execution=SimpleNamespace(capacity=40, extracellular_capacity=1),
        model=SimpleNamespace(extracellular=(SimpleNamespace(reservoir=True),)),
    )
    entries = ((0, 0, 0, 1, 1.0, 0),)
    with pytest.raises(ConfigError, match="above version 1's cap of 64"):
        sl.k4_sites(spec, None, entries)
    small = SimpleNamespace(execution=SimpleNamespace(capacity=1, extracellular_capacity=1),
                            model=spec.model)  # fmt: skip
    assert sl.k4_sites(small, None, entries) == ([0, 1], [0])
