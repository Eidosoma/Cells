"""Time-varying kind controls: schedules on the step grid (docs/INNER_MODEL_V4_DESIGN.md §7.4 (l)).

tests/kind_fixtures.py's scheduled exchange (`tests.kind.exchange@1` with its availability under the
experiment key `test_exchange_controls`, registered from outside src/cells on a test-local
registry) moves the neutral species B from a heredity cell to its outside node at the declared
rate times its availability. At the definition, on the host (test_kind_schedules_runs.py runs it):
- the schedule's breakpoints join the experiment's change times, so each is a step boundary (an
  off-nominal one inserted exactly), and the change records carry its values;
- each step's control is the schedule's value at the step's start, held between change times;
- the definition round-trips with and without its key; an omitted key is the kind's default,
  which to_dict omits, and a definition without a scheduled kind keeps today's records;
- refused: an undeclared kind's key, a breakpoint past the horizon, a value outside the control
  domain at its breakpoint, a malformed series, an operator's key that a kind owns, and registry
  clashes;
- the schedule type's own rules;
- two schedules share one implementation object and compile key.
"""

import pytest

from cells.definitions import pump_composite_spec as cs
from cells.definitions import surface_pump_v2_spec as second
from cells.definitions import surface_pump_v3_spec as ionic
from cells.definitions.specs import ConfigError, parse_spec
from cells.definitions.surface_pump_v3_spec import control_values
from cells.execution.runner import timeline
from cells.execution.state import initialise
from cells.execution.vector_windows import spec_world_key
from cells.registry import kind_registry
from cells.registry.inventory_species import add_inventory_species
from cells.registry.models import get_model
from tests import kind_fixtures as kf
from validation.tissue import pump_water_fixtures as water_fixtures

RATE = 1e-3  # fmol/s, small against B's 1 fmol in the cell.
END_S = 0.004  # Four nominal 1 ms steps.
# 0.002 is on the nominal grid; 0.0025 is not, so the grid gains a boundary there.
POINTS = ((0.0, 1.0), (0.002, 0.25), (0.0025, 0.0), (0.003, 0.5))
GRID = (0.0, 0.001, 0.002, 0.0025, 0.003, 0.004)
HELD = (1.0, 1.0, 0.25, 0.0, 0.5)  # Each step's availability, at its start.
MOVED = RATE * (1.0 * 0.002 + 0.25 * 0.0005 + 0.0 * 0.0005 + 0.5 * 0.001)


def scheduled():
    return kf.registry(exchange=kf.SCHEDULED_EXCHANGE)


def world(points=POINTS, *, end_time=END_S):
    raw = water_fixtures.heredity_cell("D", end_time=end_time)
    raw = add_inventory_species(
        raw, "B", trace_mM=1.0, diffusivity_m2_per_s=1e-10, floor_fmol=1e-12
    )
    raw = kf.declare(raw, rate=RATE)
    return raw if points is None else kf.schedule(raw, points)


def test_breakpoints_join_the_change_times_and_split_the_step_grid():
    with kind_registry.scope(scheduled()):
        spec = parse_spec(world())
        assert spec.experiment.kinds == (
            (kf.KIND_ID, kind_registry.Schedule((("availability", POINTS),))),
        )
        records = spec.experiment.changes
        assert [c.time for c in records] == [t for t, _ in POINTS]
        assert all(type(c) is ionic.KindChange for c in records)
        assert [c.kinds for c in records] == [((a,),) for _, a in POINTS]
        times = timeline(spec)
        assert tuple(times) == GRID  # 0.0025 inserted exactly.
        held = control_values(spec, times[:-1]).exchange_availability
        assert held.shape == (len(GRID) - 1, 1) and tuple(held[:, 0]) == HELD
        # The rows are the change records' rows: constant between change times.
        assert tuple(
            control_values(spec, [0.0021, 0.0024, 0.0026, 0.0039]).exchange_availability[:, 0]
        ) == (0.25, 0.25, 0.0, 0.5)
        # FR-76: bulk Schedule.values expansion matches scalar Schedule.at bit-for-bit across
        # multiple kinds and unequal multi-series breakpoints (including -0.0 signbit).
        import math
        from dataclasses import replace

        n = 512
        ts = tuple(i * 0.0001953125 for i in range(n))
        vals = tuple((i % 43) / 42.0 for i in range(n))
        s1 = kind_registry.Schedule(
            (
                ("high", tuple(zip(ts, (1.0 - v for v in vals), strict=True))),
                ("low", tuple(zip(ts[::2], vals[::2], strict=True))),
                ("neg_zero", ((0.0, -0.0), (ts[17], 0.5))),
            )
        )
        s2 = kind_registry.Schedule((("const", ((0.0, 0.25),)),))
        exp = replace(
            spec.experiment,
            end_time=ts[-1] + 1.0,
            kinds=(("tests.kind.a@1", s1), ("tests.kind.b@1", s2)),
        )
        bulk = exp._held_availabilities()
        assert len(bulk) == n
        for rec in bulk:
            expected = tuple(sch.at(rec.time) for _, sch in exp.kinds)
            assert rec.kinds == expected
            for got_k, exp_k in zip(rec.kinds, expected, strict=True):
                assert [math.copysign(1.0, x) for x in got_k] == [
                    math.copysign(1.0, x) for x in exp_k
                ]


def test_the_definition_round_trips_and_an_omitted_key_is_the_default():
    with kind_registry.scope(scheduled()):
        spec = parse_spec(world())
        raw = spec.to_dict()
        assert raw["experiment"][kf.SCHEDULE_KEY] == [
            dict(time=t, availability=a) for t, a in POINTS
        ]
        assert parse_spec(raw) == spec
        omitted = parse_spec(world(None))
        assert omitted.experiment.kinds == ((kf.KIND_ID, kf.DEFAULT_SCHEDULE),)
        assert kf.SCHEDULE_KEY not in omitted.to_dict()["experiment"]
        assert parse_spec(omitted.to_dict()) == omitted
        explicit = parse_spec(world(((0.0, 1.0),)))  # The default, written out: the same form.
        assert explicit == omitted and explicit.fingerprint == omitted.fingerprint
        held = control_values(omitted, [0.0, 0.001, 0.003]).exchange_availability
        assert held.tolist() == [[1.0], [1.0], [1.0]]
        # The default adds no change time: the grid is the nominal one.
        assert [c.time for c in omitted.experiment.changes] == [0.0]
        assert tuple(timeline(omitted)) == (0.0, 0.001, 0.002, 0.003, 0.004)


def test_a_definition_without_a_scheduled_kind_keeps_todays_records():
    spec = parse_spec(water_fixtures.heredity_cell("D", end_time=END_S))
    assert spec.experiment.kinds == ()
    assert all(type(c) is second.Change for c in spec.experiment.changes)
    with kind_registry.scope(kf.registry()):  # The exchange without a schedule: version 1.
        unscheduled = parse_spec(world(None))
        assert unscheduled.experiment.kinds == ()
        assert all(type(c) is second.Change for c in unscheduled.experiment.changes)


def test_refusals():
    with kind_registry.scope(scheduled()):
        undeclared = world()
        del undeclared["model"][kf.MODEL_KEY]
        with pytest.raises(ConfigError, match="which the model does not declare"):
            parse_spec(undeclared)
        with pytest.raises(ConfigError, match="past the horizon"):
            parse_spec(world(((0.0, 1.0), (0.005, 0.5))))
        with pytest.raises(ConfigError, match="domain invalid"):  # Rule (d), at its breakpoint.
            parse_spec(world(((0.0, 1.0), (0.002, 1.5))))
        with pytest.raises(ConfigError, match="starts at time 0"):
            parse_spec(world(((0.001, 1.0),)))
        with pytest.raises(ConfigError, match="strictly increase"):
            parse_spec(world(((0.0, 1.0), (0.002, 0.5), (0.002, 0.25))))
    claimed = kf.registry(  # An operator may not take a kind's key.
        kind_registry.Kind(
            kind_id="tests.kind.claims_water@1",
            model_key="test_claims_water",
            experiment_keys=("water_controls",),
            parse_schedule=lambda raw, base, declaration: kf.DEFAULT_SCHEDULE,
            schedule_to_dict=lambda schedule, declaration: {},
        ),
        exchange=kf.SCHEDULED_EXCHANGE,
    )
    with kind_registry.scope(claimed):
        with pytest.raises(ConfigError, match="which kind tests.kind.claims_water@1 owns"):
            parse_spec(cs.frozen_definition(water_fixtures.with_water(world())))
    registry = kf.registry(exchange=kf.SCHEDULED_EXCHANGE)
    with pytest.raises(ValueError, match="is tests.kind.exchange@1's"):
        registry.register(
            kind_registry.Kind(
                kind_id="tests.kind.other@1",
                model_key="test_other",
                experiment_keys=(kf.SCHEDULE_KEY,),
                parse_schedule=lambda raw, base, declaration: kf.DEFAULT_SCHEDULE,
                schedule_to_dict=lambda schedule, declaration: {},
            )
        )
    with pytest.raises(ValueError, match="supplies parse_schedule and schedule_to_dict"):
        registry.register(
            kind_registry.Kind(
                kind_id="tests.kind.bare@1", model_key="bare", experiment_keys=("x",)
            )
        )


def test_a_schedule_is_named_piecewise_constant_series():
    schedule = kind_registry.Schedule((("a", ((0, 1), (2.0, 0.5))), ("b", ((0.0, 3.0),))))
    assert schedule.series == (("a", ((0.0, 1.0), (2.0, 0.5))), ("b", ((0.0, 3.0),)))
    assert schedule.names == ("a", "b") and schedule.times == (0.0, 2.0)
    assert schedule.at(1.999) == (1.0, 3.0) and schedule.at(2.0) == (0.5, 3.0)
    assert schedule.values("a", [0.0, 1.0, 2.0, 7.0]).tolist() == [1.0, 1.0, 0.5, 0.5]
    for bad in ((), (("a", ()),), (("a", ((0.0, 1.0),)), ("a", ((0.0, 1.0),))),
                (("a", ((0.0, float("nan")),)),), (("a", ((0.0, True),)),)):  # fmt: skip
        with pytest.raises(ConfigError):
            kind_registry.Schedule(bad)
    points = kind_registry.parse_series([dict(time=0, value=0.0), dict(time=1.5, value=1)], "u")
    assert points == ((0.0, 0.0), (1.5, 1.0))
    assert kind_registry.series_to_dict(points) == [
        dict(time=0.0, value=0.0),
        dict(time=1.5, value=1.0),
    ]
    with pytest.raises(ConfigError, match="in \\[0, 1\\]"):
        kind_registry.parse_series([dict(time=0, value=2.0)], "u")
    assert kind_registry.parse_series([dict(time=0, value=-2.0)], "u", unit_interval=False) == (
        (0.0, -2.0),
    )
    with pytest.raises(ConfigError, match="missing"):
        kind_registry.parse_series([dict(time=0)], "u")


def test_two_schedules_share_one_implementation_object_and_compile_key():
    with kind_registry.scope(scheduled()):
        one = parse_spec(world())
        two = parse_spec(world(((0.0, 0.5), (0.001, 1.0))))
        model = get_model(one.model)
        assert get_model(two.model) is model
        assert spec_world_key(model, one, initialise(one)) == spec_world_key(
            model, two, initialise(two)
        )


def test_fr79_byte_signature_and_row_deduplication_edge_cases():
    """FR-79: exact IEEE-754 byte keying preserves -0.0 vs +0.0, NaN, shapes, dtypes and order."""
    from typing import NamedTuple

    import numpy as np

    from cells.execution.schedule import array_signature, unique_control_rows

    class Pair(NamedTuple):
        a: object
        b: object

    assert array_signature(np.array([0.0])) != array_signature(np.array([-0.0]))
    assert array_signature(np.array([np.nan])) != array_signature(np.array([0.0]))
    assert array_signature(np.array([0.0], dtype=np.float64)) != array_signature(
        np.array([0], dtype=np.int64)
    )
    assert array_signature(np.zeros((2, 1))) != array_signature(np.zeros((1, 2)))
    assert array_signature(np.float64(1.0)) != array_signature(np.array([1.0], dtype=np.float64))
    assert array_signature(np.float64(1.0))[1] == ()
    assert array_signature(np.array([1.0], dtype=np.float64))[1] == (1,)
    with pytest.raises(TypeError):
        array_signature(np.array([object()], dtype=object))
    with pytest.raises(TypeError):
        unique_control_rows(Pair(np.array([object()], dtype=object), np.zeros((1, 0))), Pair)

    stacked = Pair(
        np.array([[0.0], [-0.0], [0.0], [np.nan], [1.0], [-0.0]], dtype=np.float64),
        np.zeros((6, 0), dtype=np.float64),
    )
    rows = unique_control_rows(stacked, Pair)
    assert len(rows) == 4
    assert np.copysign(1.0, rows[0].a[0]) == 1.0
    assert np.copysign(1.0, rows[1].a[0]) == -1.0
    assert np.isnan(rows[2].a[0])
    assert float(rows[3].a[0]) == 1.0
    assert all(r.b.shape == (0,) for r in rows)


def test_fr79_fast_initial_validation_refusal_and_validity_parity(monkeypatch):
    """FR-79: exact refusal parity at row #999 of 1,000-row mixed schedules (NaN, negative
    availability, invalid rotor torque/lock, invalid operator control), singular composite view
    LinAlgError parity, unkeyed membrane_process non-aliasing, and exact validity parity on a
    multi-thousand-row schedule with distinct continuous channel values + periodic rotor."""
    from types import SimpleNamespace

    import numpy as np

    from cells.definitions import surface_pump_v3_spec as v3_spec
    from cells.kinds import transporter
    from cells.models import pump_composite, surface_pump_v3
    from tests.unit import test_rotary_load_runs as rlr

    # 1. Plant invalid kind availability at row #999 through parse_spec() on a 1,000-row schedule.
    n = 1000
    pts_ok = tuple((i * 1e-4, 0.1 + 0.8 * (i / n)) for i in range(n))
    with kind_registry.scope(scheduled()):
        spec_ok = parse_spec(world(pts_ok, end_time=0.2))
        assert len(spec_ok.experiment.changes) == n
        for bad_val in (-0.1, 1.5):
            pts_bad = pts_ok[:-1] + ((pts_ok[-1][0], bad_val),)
            with pytest.raises(ConfigError, match="domain invalid"):
                parse_spec(world(pts_bad, end_time=0.2))

    # 2. Composite + turned rotor + 1,000 distinct continuous channel rows + 25 periodic torques:
    #    parse cleanly, verify validity parity against control_domain_valid, and verify refusal
    #    parity for planted NaN, negative availability, bad rotor torque/lock, and bad operator
    #    control at row #999.
    raw = rlr.world_b()
    raw["experiment"]["end_time"] = 1.0
    raw["experiment"]["observation_times"] = [0.0, 1.0]
    raw["model"]["channels"] = [
        {
            "id": "kleak_0",
            "membrane_id": raw["model"]["membranes"][0]["id"],
            "kinetic_law": v3_spec.KLEAK_LAW_ID,
            "max_permeability_m_per_s": 1e-12,
            "abundance": 1.0,
            "initial_gate": [],
            "permeant_ions": [{"species_id": "K", "relative_permeability": 1.0}],
        }
    ]
    raw["execution"]["channel_capacity"] = 1
    dt_pts = [i / n for i in range(n)]
    raw["experiment"]["channel_controls"] = [
        {
            "channel_id": "kleak_0",
            "schedule": [
                {"time": t, "availability": 0.1 + 0.8 * (i / n)} for i, t in enumerate(dt_pts)
            ],
        }
    ]
    raw["experiment"][transporter.ROTOR_SCHEDULE_KEY][0]["torque"] = [
        {"time": t, "torque_pN_nm": -0.5 - 0.05 * (i % 25)} for i, t in enumerate(dt_pts)
    ]
    raw["experiment"][transporter.ROTOR_SCHEDULE_KEY][0]["lock"] = [{"time": 0.0, "locked": 0}]

    spec = parse_spec(raw)
    assert len(spec.experiment.changes) == n
    model = pump_composite.model_for(spec.model)
    small = pump_composite.compact(spec)
    state, p = model.initial_values(small)
    controls = cs.control_values(small, [c.time for c in small.experiment.changes])

    # Spot-check exact parity between _HostInitialValidator and control_domain_valid.
    inner_spec = cs.projection(small)
    inner_structure = surface_pump_v3.structure(inner_spec.model)
    inner_state, inner_p = surface_pump_v3.initial_values(inner_spec, structure=inner_structure)
    inner_controls = v3_spec.control_values(inner_spec, [c.time for c in inner_spec.experiment.changes])
    inner_ctype = surface_pump_v3.kind_types(inner_structure).Control
    validator = surface_pump_v3._HostInitialValidator(inner_state, inner_p, structure=inner_structure)
    with np.errstate(all="ignore"):
        for idx in (0, 17, 500, n - 1):
            row = inner_ctype(*(v[idx] for v in inner_controls))
            expected = bool(
                surface_pump_v3.control_domain_valid(
                    inner_state, row, inner_p, inner_p.active, xp=np, structure=inner_structure
                )
            )
            assert validator.check(row) is expected is True

        # Plant invalid values at row #999 on inner and composite control arrays and check refusal
        # parity against control_domain_valid.
        planted = (
            ("channel", np.nan),
            ("channel", -0.1),
            ("cycle_availability", -0.05),
            ("rotor_torque_pN_nm", np.nan),
            ("rotor_torque_pN_nm", np.inf),
            ("rotor_lock", 0.5),
            ("rotor_lock", np.nan),
        )
        for field_name, bad in planted:
            mutated = np.array(getattr(controls, field_name), copy=True)
            mutated[n - 1] = bad
            bad_controls = controls._replace(**{field_name: mutated})
            assert not model._check_initial_controls_host(state, p, bad_controls)
            bad_row = model.CONTROL_TYPE(*(v[n - 1] for v in bad_controls))
            assert not bool(model.control_domain_valid(state, bad_row, p, p.active, xp=np))

    # 3. Plant an invalid operator control (NaN and negative water availability) at row #999
    #    of a 1,000-row water composite schedule.
    wraw = cs.frozen_definition(water_fixtures.with_water(water_fixtures.heredity_cell("D", end_time=1.0)))
    wraw["experiment"]["water_controls"][0]["schedule"] = [
        {"time": t, "availability": 0.2 + 0.6 * (i / n)} for i, t in enumerate(dt_pts)
    ]
    wspec = parse_spec(wraw)
    assert len(wspec.experiment.changes) == n
    wmodel = pump_composite.model_for(wspec.model)
    wsmall = pump_composite.compact(wspec)
    wstate, wp = wmodel.initial_values(wsmall)
    wcontrols = cs.control_values(wsmall, [c.time for c in wsmall.experiment.changes])
    with np.errstate(all="ignore"):
        assert wmodel._check_initial_controls_host(wstate, wp, wcontrols)
        for bad in (np.nan, -0.25, 1.25):
            mutated = np.array(wcontrols.water, copy=True)
            mutated[n - 1] = bad
            bad_wcontrols = wcontrols._replace(water=mutated)
            assert not wmodel._check_initial_controls_host(wstate, wp, bad_wcontrols)
            bad_wrow = wmodel.CONTROL_TYPE(*(v[n - 1] for v in bad_wcontrols))
            assert not bool(wmodel.control_domain_valid(wstate, bad_wrow, wp, wp.active, xp=np))

    # 4. Also test refusal through parse_spec() when an out-of-range torque blows the rotor's
    #    ARGUMENT_BOUND at row #999 (passes JSON schema parsing, refused in check_definition).
    raw_bad_torque = rlr.world_b()
    raw_bad_torque["experiment"]["end_time"] = 1.0
    raw_bad_torque["experiment"]["observation_times"] = [0.0, 1.0]
    raw_bad_torque["experiment"][transporter.ROTOR_SCHEDULE_KEY][0]["torque"] = [
        {"time": t, "torque_pN_nm": -0.5 - 0.05 * (i % 25) if i < n - 1 else 1e6}
        for i, t in enumerate(dt_pts)
    ]
    raw_bad_torque["experiment"][transporter.ROTOR_SCHEDULE_KEY][0]["lock"] = [
        {"time": 0.0, "locked": 0}
    ]
    with pytest.raises(ConfigError, match="domain invalid"):
        parse_spec(raw_bad_torque)

    # 5. Unkeyed membrane_process calls on _HostInitialValidator.check never alias or pollute
    #    _row_cache / _proc_cache.
    row0 = inner_ctype(*(v[0] for v in inner_controls))

    def proc_good(ci, co, vol, vm, *, xp):
        return SimpleNamespace(flux=0.0, heat=0.0, valid=True)

    def proc_bad(ci, co, vol, vm, *, xp):
        return SimpleNamespace(flux=0.0, heat=0.0, valid=False)
    with np.errstate(all="ignore"):
        assert validator.check(row0) is True
        assert validator.check(row0, membrane_process=proc_good) is True
        assert validator.check(row0, membrane_process=proc_bad) is False
        assert validator.check(row0) is True
        assert validator.check(row0, membrane_process=proc_bad, process_key=("bad",)) is False
        assert validator.check(row0, membrane_process=proc_good, process_key=("good",)) is True

    # 6. Singular linear solve (LinAlgError) inside composite self.view() returns False identically
    #    to control_domain_valid, and op.control_valid runs before self.view().
    view_calls = []

    def singular_view(*args, **kwargs):
        view_calls.append(1)
        raise np.linalg.LinAlgError("singular capacitance matrix")

    monkeypatch.setattr(wmodel, "view", singular_view)
    with np.errstate(all="ignore"):
        bad_first = wcontrols._replace(water=np.full_like(wcontrols.water, -0.25))
        assert wmodel._check_initial_controls_host(wstate, wp, bad_first) is False
        assert view_calls == []
        bad_first_row = wmodel.CONTROL_TYPE(*(v[0] for v in bad_first))
        assert bool(wmodel.control_domain_valid(wstate, bad_first_row, wp, wp.active, xp=np)) is False
        assert wmodel._check_initial_controls_host(wstate, wp, wcontrols) is False
        assert len(view_calls) == 1
        good_row0 = wmodel.CONTROL_TYPE(*(v[0] for v in wcontrols))
        assert bool(wmodel.control_domain_valid(wstate, good_row0, wp, wp.active, xp=np)) is False


def test_fr79_fr85_scheduled_rotor_controls_validation_parity():
    """FR-79 + FR-85: exact host initial-state schedule validation parity for multi-row
    scheduled rotor direction, scalar drag, and 2D [V, W] coupled SPD viscous resistance on both
    cells.model.resolved_pump_tissue@3 (_HostInitialValidator) and
    cells.model.resolved_pump_composite@1 (_check_initial_controls_host)."""
    import copy

    import numpy as np

    from cells.definitions import surface_pump_v3_spec as v3_spec
    from cells.execution.schedule import unique_control_rows
    from cells.kinds import transporter
    from cells.models import pump_composite, surface_pump_v3
    from tests.unit import test_cycle_kind as tc
    from tests.unit import test_rotary_load_runs as rlr

    n = 60
    dt_pts = [i / n for i in range(n)]

    def add_continuous_channel(raw):
        raw["experiment"]["end_time"] = 1.0
        raw["experiment"]["observation_times"] = [0.0, 1.0]
        raw["model"]["channels"] = [
            {
                "id": "kleak_0",
                "membrane_id": raw["model"]["membranes"][0]["id"],
                "kinetic_law": v3_spec.KLEAK_LAW_ID,
                "max_permeability_m_per_s": 1e-12,
                "abundance": 1.0,
                "initial_gate": [],
                "permeant_ions": [{"species_id": "K", "relative_permeability": 1.0}],
            }
        ]
        raw["execution"]["channel_capacity"] = 1
        raw["experiment"]["channel_controls"] = [
            {
                "channel_id": "kleak_0",
                "schedule": [
                    {"time": t, "availability": 0.1 + 0.8 * (i / n)} for i, t in enumerate(dt_pts)
                ],
            }
        ]
        return raw

    # 1. Uncoupled turned + free rotor on composite with multi-row direction + scalar drag.
    raw_unc = add_continuous_channel(rlr.world_b())
    patch_id = raw_unc["model"][transporter.MODEL_KEY]["rotors"][0]["host"]
    raw_unc["model"][transporter.MODEL_KEY]["rotors"].append(
        tc.shaft("r_free", None, (0.05, "Hz"), 1, host=patch_id)
    )
    raw_unc["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
        {
            "rotor_id": "r0",
            "torque": [{"time": t, "torque_pN_nm": -0.4 - 0.05 * (i % 5)} for i, t in enumerate(dt_pts)],
            "lock": [{"time": 0.0, "locked": 0}],
            "direction": [
                {"time": t, "direction": 1 if (i % 4) < 2 else -1} for i, t in enumerate(dt_pts)
            ],
            "drag": [
                {"time": t, "drag": 0.02 + 0.01 * (i % 3)} for i, t in enumerate(dt_pts)
            ],
        },
        {
            "rotor_id": "r_free",
            "torque": [{"time": 0.0, "torque_pN_nm": 0.5}],
            "drag": [
                {"time": t, "drag": 0.05 + 0.02 * (i % 2)} for i, t in enumerate(dt_pts)
            ],
        },
    ]
    spec_unc = parse_spec(raw_unc)
    assert len(spec_unc.experiment.changes) == n
    model_unc = pump_composite.model_for(spec_unc.model)
    small_unc = pump_composite.compact(spec_unc)
    st_unc, p_unc = model_unc.initial_values(small_unc)
    ctrl_unc = cs.control_values(small_unc, [c.time for c in small_unc.experiment.changes])

    inner_unc = cs.projection(small_unc)
    struct_unc = surface_pump_v3.structure(inner_unc.model)
    ist_unc, ip_unc = surface_pump_v3.initial_values(inner_unc, structure=struct_unc)
    ictrl_unc = v3_spec.control_values(inner_unc, [c.time for c in inner_unc.experiment.changes])
    ictype_unc = surface_pump_v3.kind_types(struct_unc).Control
    bound_unc = surface_pump_v3._kinds(struct_unc)[0]
    kfields_unc = surface_pump_v3._kind_control_fields(bound_unc, ictype_unc._fields)
    assert kfields_unc == tuple(bound_unc.control_fields)
    assert {"rotor_direction", "rotor_drag_gamma"} <= set(kfields_unc)

    val_unc = surface_pump_v3._HostInitialValidator(ist_unc, ip_unc, structure=struct_unc)
    with np.errstate(all="ignore"):
        assert model_unc._check_initial_controls_host(st_unc, p_unc, ctrl_unc) is True
        for idx in (0, 1, 2, 17, n - 1):
            row = ictype_unc(*(v[idx] for v in ictrl_unc))
            expected = bool(
                surface_pump_v3.control_domain_valid(
                    ist_unc, row, ip_unc, ip_unc.active, xp=np, structure=struct_unc
                )
            )
            assert val_unc.check(row) is expected is True

        # Plant invalid direction and drag at the last row after caches are warm.
        planted_unc = (
            ("rotor_direction", 0, 0.0),
            ("rotor_direction", 0, 2.0),
            ("rotor_direction", 0, np.nan),
            ("rotor_direction", 1, -1.0),  # free rotor refuses direction != +1
            ("rotor_drag_gamma", 0, -1e-3),
            ("rotor_drag_gamma", 0, np.nan),
            ("rotor_drag_gamma", 0, np.inf),
            ("rotor_drag_gamma", 1, 0.0),  # free rotor refuses zero drag
        )
        for field_name, col_idx, bad_val in planted_unc:
            mut = np.array(getattr(ctrl_unc, field_name), copy=True)
            mut[n - 1, col_idx] = bad_val
            bad_ctrls = ctrl_unc._replace(**{field_name: mut})
            assert model_unc._check_initial_controls_host(st_unc, p_unc, bad_ctrls) is False
            bad_row = model_unc.CONTROL_TYPE(*(v[n - 1] for v in bad_ctrls))
            assert bool(model_unc.control_domain_valid(st_unc, bad_row, p_unc, p_unc.active, xp=np)) is False

            imut = np.array(getattr(ictrl_unc, field_name), copy=True)
            imut[n - 1, col_idx] = bad_val
            ibad_row = ictype_unc(*(v[n - 1] for v in ictrl_unc._replace(**{field_name: imut})))
            assert val_unc.check(ibad_row) is False
            assert (
                bool(
                    surface_pump_v3.control_domain_valid(
                        ist_unc, ibad_row, ip_unc, ip_unc.active, xp=np, structure=struct_unc
                    )
                )
                is False
            )

    # 2. Coupled 2-rotor group + uncoupled free sibling on composite with 2D [N, V, W] scheduled
    #    SPD resistance, scheduled direction, and scheduled uncoupled drag.
    raw_coup = add_continuous_channel(rlr.world_b())
    pop0 = raw_coup["model"][transporter.MODEL_KEY]["populations"][0]
    pop1 = copy.deepcopy(pop0)
    pop1["id"] = "m1"
    raw_coup["model"][transporter.MODEL_KEY]["populations"] = [pop0, pop1]
    raw_coup["model"][transporter.MODEL_KEY]["rotors"] = [
        tc.shaft("r0", "m0", (0.15, "rad_per_s"), 1, host=patch_id),
        tc.shaft("r1", "m1", (0.15, "rad_per_s"), 1, host=patch_id),
        tc.shaft("r_free", None, (0.20, "rad_per_s"), 1, host=patch_id),
    ]
    r_a = [[0.15, -0.02], [-0.02, 0.15]]
    r_b = [[0.25, -0.04], [-0.04, 0.25]]
    r_c = [[0.18, 0.015], [0.015, 0.18]]
    mats = (r_a, r_b, r_c)
    raw_coup["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        {
            "id": "pair_01",
            "rotors": ["r0", "r1"],
            "resistance": {"per": "rad_per_s", "matrix": r_a},
        }
    ]
    raw_coup["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
        {
            "rotor_id": "r0",
            "torque": [{"time": 0.0, "torque_pN_nm": -0.3}],
            "direction": [
                {"time": t, "direction": 1 if (i % 6) < 3 else -1} for i, t in enumerate(dt_pts)
            ],
        },
        {
            "rotor_id": "r_free",
            "torque": [{"time": 0.0, "torque_pN_nm": 0.2}],
            "drag": [{"time": t, "drag": 0.20 + 0.05 * (i % 2)} for i, t in enumerate(dt_pts)],
        },
    ]
    raw_coup["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
        {
            "coupling_id": "pair_01",
            "resistance": [{"time": t, "matrix": mats[i % 3]} for i, t in enumerate(dt_pts)],
        }
    ]
    spec_coup = parse_spec(raw_coup)
    assert len(spec_coup.experiment.changes) == n
    model_coup = pump_composite.model_for(spec_coup.model)
    small_coup = pump_composite.compact(spec_coup)
    st_coup, p_coup = model_coup.initial_values(small_coup)
    ctrl_coup = cs.control_values(small_coup, [c.time for c in small_coup.experiment.changes])

    inner_coup = cs.projection(small_coup)
    struct_coup = surface_pump_v3.structure(inner_coup.model)
    ist_coup, ip_coup = surface_pump_v3.initial_values(inner_coup, structure=struct_coup)
    ictrl_coup = v3_spec.control_values(inner_coup, [c.time for c in inner_coup.experiment.changes])
    ictype_coup = surface_pump_v3.kind_types(struct_coup).Control
    bound_coup = surface_pump_v3._kinds(struct_coup)[0]
    kfields_coup = surface_pump_v3._kind_control_fields(bound_coup, ictype_coup._fields)
    assert kfields_coup == tuple(bound_coup.control_fields)
    assert {
        "rotor_direction",
        "rotor_resistance_matrix_ctrl",
        "rotor_resistance_chol_ctrl",
    } <= set(kfields_coup)

    # Verify unique_control_rows preserves 2D [V, W] matrix shapes and deduplicates repeated rows.
    dup_ictrl = ictype_coup(*(np.concatenate([v[:6], v[:6]], axis=0) for v in ictrl_coup))
    uniq_dup = unique_control_rows(dup_ictrl, ictype_coup)
    assert len(uniq_dup) == 6
    assert all(r.rotor_resistance_matrix_ctrl.shape == (3, 3) for r in uniq_dup)
    assert all(r.rotor_resistance_chol_ctrl.shape == (3, 3) for r in uniq_dup)

    val_coup = surface_pump_v3._HostInitialValidator(ist_coup, ip_coup, structure=struct_coup)
    with np.errstate(all="ignore"):
        assert model_coup._check_initial_controls_host(st_coup, p_coup, ctrl_coup) is True
        for idx in (0, 1, 2, 3, n - 1):
            row = ictype_coup(*(v[idx] for v in ictrl_coup))
            expected = bool(
                surface_pump_v3.control_domain_valid(
                    ist_coup, row, ip_coup, ip_coup.active, xp=np, structure=struct_coup
                )
            )
            assert val_coup.check(row) is expected is True

        def mut_coup(field_name, fn):
            arr = np.array(getattr(ctrl_coup, field_name), copy=True)
            fn(arr[n - 1])
            bad_ctrls = ctrl_coup._replace(**{field_name: arr})
            assert model_coup._check_initial_controls_host(st_coup, p_coup, bad_ctrls) is False
            bad_row = model_coup.CONTROL_TYPE(*(v[n - 1] for v in bad_ctrls))
            assert (
                bool(model_coup.control_domain_valid(st_coup, bad_row, p_coup, p_coup.active, xp=np))
                is False
            )

            iarr = np.array(getattr(ictrl_coup, field_name), copy=True)
            fn(iarr[n - 1])
            ibad_row = ictype_coup(*(v[n - 1] for v in ictrl_coup._replace(**{field_name: iarr})))
            assert val_coup.check(ibad_row) is False
            assert (
                bool(
                    surface_pump_v3.control_domain_valid(
                        ist_coup, ibad_row, ip_coup, ip_coup.active, xp=np, structure=struct_coup
                    )
                )
                is False
            )

        mut_coup("rotor_direction", lambda r: r.__setitem__(0, 0.0))
        mut_coup("rotor_direction", lambda r: r.__setitem__(2, -1.0))  # free rotor
        mut_coup("rotor_resistance_matrix_ctrl", lambda m: m.__setitem__((0, 1), m[0, 1] + 1e-2))  # asymmetric
        mut_coup("rotor_resistance_matrix_ctrl", lambda m: m.__setitem__((0, 2), 1e-3))  # cross-group
        mut_coup("rotor_resistance_matrix_ctrl", lambda m: m.__setitem__((0, 0), np.nan))
        mut_coup("rotor_resistance_chol_ctrl", lambda c: c.__setitem__((1, 0), 1e-3))  # lower triangle
        mut_coup("rotor_resistance_chol_ctrl", lambda c: c.__setitem__((0, 2), 1e-6))  # cross-group (F4)
        mut_coup("rotor_resistance_chol_ctrl", lambda c: c.__setitem__((0, 0), 0.0))  # broken Cholesky
        mut_coup("rotor_resistance_chol_ctrl", lambda c: c.__setitem__((2, 2), np.nan))

    # Reversed rotor_controls input order canonicalizes to model order (F2 round-trip parity).
    raw_rev_order = copy.deepcopy(raw_coup)
    raw_rev_order["experiment"][transporter.ROTOR_SCHEDULE_KEY] = list(
        reversed(raw_rev_order["experiment"][transporter.ROTOR_SCHEDULE_KEY])
    )
    spec_rev_order = parse_spec(raw_rev_order)
    assert spec_rev_order == spec_coup
    assert parse_spec(spec_rev_order.to_dict()) == spec_rev_order

    # 3. End-to-end parse_spec() refusal on the last row (non-SPD, rank-1 singular PSD, and
    #    ARGUMENT_BOUND blowup).
    for bad_mat in ([[0.15, 0.20], [0.20, 0.15]], [[0.15, 0.15], [0.15, 0.15]]):
        raw_bad_spd = copy.deepcopy(raw_coup)
        raw_bad_spd["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY][0]["resistance"][-1][
            "matrix"
        ] = bad_mat
        with pytest.raises(ConfigError, match="not symmetric positive definite"):
            parse_spec(raw_bad_spd)

    raw_bad_arg = copy.deepcopy(raw_coup)
    raw_bad_arg["experiment"][transporter.ROTOR_SCHEDULE_KEY][0]["torque"] = [
        {"time": t, "torque_pN_nm": -0.3 if i < n - 1 else 1e6} for i, t in enumerate(dt_pts)
    ]
    with pytest.raises(ConfigError, match="domain invalid"):
        parse_spec(raw_bad_arg)
