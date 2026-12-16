"""Windowing is storage partitioning, not different physics or a different clock."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.execution import runner, windows
from cells.execution.errors import NumericalError
from cells.execution.grid import EventGrid
from cells.execution.runner import branch_checkpoint, run, timeline, validate_checkpoint
from cells.execution.windows import WindowPolicy, iter_windows, plan_windows, run_windowed
from cells.records.io import _sha256, load_snapshot
from cells.records.window_io import write_windowed_run
from cells.registry.models import get_model
from tests.batch_fixtures import MODELS, ROUTES, WIDTHS, short_spec, synthetic_pair


def assert_windows(parts, full):
    for name, values in zip(full.history._fields, full.history, strict=True):
        np.testing.assert_array_equal(
            np.concatenate(
                [getattr(w.history, name)[0 if i == 0 else 1 :] for i, w in enumerate(parts)]
            ),
            values,
        )
    np.testing.assert_array_equal(
        np.concatenate([w.times[0 if i == 0 else 1 :] for i, w in enumerate(parts)]), full.times
    )
    for name, value in vars(full.observations).items():
        np.testing.assert_array_equal(
            np.concatenate([getattr(w.observations, name) for w in parts]), value
        )
    assert parts[-1].final.step_index == full.final.step_index
    for a, b in zip(parts[-1].final.state, full.final.state, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("short_world,width", WIDTHS, indirect=["short_world"])
def test_exact_full_parity_and_read_only(short_world, width):
    spec = short_world(0.5)  # Ten steps: ten windows, two (the last padded), and one.
    full = run(spec)
    parts = list(iter_windows(spec, WindowPolicy(width)))
    assert_windows(parts, full)
    assert len(parts) == plan_windows(spec, WindowPolicy(width)).window_count
    aggregate = {}
    for part in parts:
        assert len(part.times) <= width + 1
        for a in (*part.history, part.times, *vars(part.observations).values()):
            assert not a.flags.writeable
        windows.merge_diagnostics(aggregate, part.diagnostics)
    assert aggregate == full.diagnostics


@pytest.mark.parametrize("short_world", ROUTES, indirect=True)
def test_eager_windows_exact_parity(short_world):
    spec = short_world(0.0073, jit=False)
    assert_windows(list(iter_windows(spec, WindowPolicy(1))), run(spec))


@pytest.mark.parametrize("short_world", ROUTES, indirect=True)
def test_complete_resume_can_change_window_and_recording_policy(short_world, tmp_path):
    spec = short_world(0.5)
    full = run(spec)
    boundary = float(full.times[len(full.times) // 2])
    root = tmp_path / "original"
    write_windowed_run(root, spec, WindowPolicy(7, "checkpoints"), checkpoint_times=[boundary])
    step = full.checkpoint_at(boundary).step_index
    saved = load_snapshot(root / f"snapshots/step-{step:010d}")
    suffix = run(spec, saved.checkpoint)
    parts = list(iter_windows(saved.spec, WindowPolicy(2, "full"), saved.checkpoint))
    assert_windows(parts, suffix)
    zero = list(iter_windows(spec, WindowPolicy(2), full.final))
    assert len(zero) == len(zero[0].times) == 1
    assert_windows(zero, run(spec, full.final))


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("remaining", [0, 1])
@pytest.mark.parametrize("width", [1, 7])
def test_late_restart_preflight_checks_the_complete_clock_in_bounded_chunks(
    monkeypatch, name, remaining, width
):
    import jax

    from cells.execution.schedule import control_values

    spec = short_spec(name, 0.5)
    full = run(spec)
    point = full.checkpoint_at(float(full.times[-1 - remaining]))
    model = get_model(spec.model)
    original = model.check_steps
    checked = []

    def check(definition, steps, controls):
        original(definition, steps, controls)
        checked.append((steps.copy(), jax.tree.map(np.copy, controls)))

    monkeypatch.setattr(model, "check_steps", check)
    plan = plan_windows(spec, WindowPolicy(width), point)
    assert plan.start_step == point.step_index
    assert plan.window_count == 1
    # These short complete clocks fit one storage-capped validation chunk.
    # Tiny execution windows must not repeat whole-model admission per step.
    assert len(checked) == 1
    np.testing.assert_array_equal(np.concatenate([s for s, _ in checked]), np.diff(full.times))
    actual_controls = jax.tree.map(
        lambda *arrays: np.concatenate(arrays), *(controls for _, controls in checked)
    )
    for actual, expected in zip(
        jax.tree.leaves(actual_controls),
        jax.tree.leaves(control_values(spec, full.times[:-1])),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)


def test_completed_restart_still_refuses_an_invalid_historical_step(monkeypatch):
    from cells.execution.resources import trace_bytes

    raw = synthetic_pair().worlds[0].simulation.to_dict()
    raw["experiment"]["contact"]["schedule"].append({"time": 0.5, "open_fractions": [0]})
    spec = parse_spec(raw)
    full = run(spec)
    model = get_model(spec.model)
    original = model.check_steps
    calls = []

    def check(definition, steps, controls):
        original(definition, steps, controls)
        calls.append(len(steps))
        if np.any(controls > 0):
            raise ConfigError("Rejected historical control")

    monkeypatch.setattr(model, "check_steps", check)
    # A large requested chunk must still obey the existing storage cap. The
    # terminal checkpoint itself fits; earlier nonzero controls remain checked.
    base = trace_bytes(spec, 0, 0)
    per_step = trace_bytes(spec, 1, 0) - base
    terminal_storage = 2 * trace_bytes(spec, 0, 2) + 2 * base
    spec = replace(
        spec, execution=replace(spec.execution, max_trace_bytes=terminal_storage + per_step)
    )
    with pytest.raises(ConfigError, match="Rejected historical control"):
        plan_windows(spec, WindowPolicy(1000), full.final)
    assert max(calls) <= (spec.execution.max_trace_bytes - base) // per_step


@pytest.mark.parametrize("width", [1, 2, 7, 256])
def test_events_observations_boundaries_and_future_branch(width):
    spec = synthetic_pair().worlds[0].simulation
    data = spec.to_dict()
    data["experiment"]["observation_times"] = [0, 0.071, 0.1, 0.137, 0.2, 0.5, 1]
    spec = parse_spec(data)
    full = run(spec)
    assert_windows(list(iter_windows(spec, WindowPolicy(width))), full)
    checkpoint = full.checkpoint_at(0.5)
    changed = spec.to_dict()
    changed["experiment"]["contact"]["schedule"].append({"time": 0.5, "open_fractions": [0.25]})
    changed["experiment"]["end_time"] = 1.37
    changed["experiment"]["observation_times"].append(1.37)
    changed = parse_spec(changed)
    branched = branch_checkpoint(spec, checkpoint, changed)
    assert_windows(
        list(iter_windows(changed, WindowPolicy(width), branched)), run(changed, branched)
    )
    changed = changed.to_dict()
    changed["experiment"]["contact"]["schedule"][0]["open_fractions"] = [0.5]
    with pytest.raises(ConfigError, match="rewrite"):
        branch_checkpoint(spec, checkpoint, parse_spec(changed))


def motionless(data):
    """The shared world with every rate zero: no step is too long for it."""
    parameters = data["model"]["parameters"]
    parameters["reaction"].update(forward_rate=[0, 0], reverse_rate=[0, 0])
    parameters["contacts"][0]["permeability"] = [0, 0]


@pytest.mark.parametrize(
    "scale", [float.fromhex("0x0.0000000000001p-1022"), 2**-30, 0.03, 0.1, 2.0**400]
)
def test_lazy_grid_exact_float_products_events_and_near_collisions(scale, config_data):
    """The clock is the float products of the step, the end and the one event that splits a step;
    an event a rounding below a point, and one a rounding above another, are those points (D283)."""
    motionless(config_data)
    end = 13 * scale
    config_data["execution"]["dt"] = scale
    config_data["experiment"].update(end_time=end, observation_times=[0, end])
    below, above = np.nextafter(4 * scale, 0), np.nextafter(6 * scale, end)
    points = sorted({0.0, 2 * scale, 3.13 * scale, below, above, end})
    config_data["experiment"]["contact"]["schedule"] = [
        {"time": float(t), "open_fractions": [0]} for t in points
    ]
    spec = parse_spec(config_data)
    old, new = timeline(spec), EventGrid(spec)
    np.testing.assert_array_equal(np.asarray(new), old)
    products = {i * scale for i in range(13)}
    np.testing.assert_array_equal(old, sorted(products | {3.13 * scale, end}))
    near = ((below, 4 * scale), (above, 6 * scale))
    assert new.snapped == tuple(pair for pair in near if pair[0] not in products)
    for index, time in enumerate(old):
        assert new.exact_index(time) == index
    assert new[-1] == end
    with pytest.raises(TypeError):
        new[:2]
    with pytest.raises(IndexError):
        _ = new[len(new)]


def test_large_lazy_grid_has_only_event_sized_metadata(config_data):
    config_data["execution"].update(dt=1, max_steps=2**31 - 1)
    config_data["experiment"].update(end_time=2**31 - 3, observation_times=[0])
    config_data["experiment"]["contact"]["schedule"] = [
        {"time": 0, "open_fractions": [0]},
        {"time": 0.137, "open_fractions": [1]},
    ]
    grid = EventGrid(parse_spec(config_data))
    assert len(grid) == 2**31 - 1
    assert len(grid.extras) == 1
    assert grid.exact_index(2**31 - 3) == len(grid) - 1
    assert grid[1000000] == 999999.0


def test_time_ratio_underflow_preserves_zero_and_end(config_data):
    config_data["execution"]["dt"] = 1e200
    config_data["experiment"].update(end_time=1e-200, observation_times=[0])
    config_data["experiment"]["contact"]["schedule"] = [{"time": 0, "open_fractions": [0]}]
    spec = parse_spec(config_data)
    np.testing.assert_array_equal(np.asarray(EventGrid(spec)), timeline(spec))
    assert len(EventGrid(spec)) == 2


def test_observation_accounting_comparison_spans_windows(monkeypatch):
    spec = short_spec("reaction_transport_chain", 0.004)
    data = spec.to_dict()
    data["execution"]["dt"] = 0.001
    data["experiment"]["observation_times"] = [0.0003, 0.0013, 0.0023, 0.0033]
    spec = parse_spec(data)
    full = run(spec)
    model = get_model(spec.model)
    original = model.check_values
    compared = []

    def check(state, definition):
        if state[0].ndim == 3 and len(state[0]) == 2:
            compared.append(state[0].copy())
        return original(state, definition)

    monkeypatch.setattr(model, "check_values", check)
    run_windowed(spec, WindowPolicy(1))
    values = getattr(full.observations, model.STATE_TYPE._fields[0])
    for i in range(len(values) - 1):
        assert any(np.array_equal(v, values[i : i + 2]) for v in compared)


@pytest.mark.parametrize("recording", ["full", "observations", "checkpoints"])
def test_unrecorded_invalid_numerical_state_is_refused(monkeypatch, recording, tmp_path):
    import jax.numpy as jnp

    spec = synthetic_pair().worlds[0].simulation
    model = get_model(spec.model)
    original = model.rhs

    def invalid(state, control, params, active):
        slope = original(state, control, params, active)
        return slope._replace(amount=jnp.where(control[0] > 0, jnp.nan, slope.amount))

    monkeypatch.setattr(model, "rhs", invalid)
    root = tmp_path / recording
    with pytest.raises(NumericalError, match="Non-finite"):
        write_windowed_run(root, spec, WindowPolicy(2, recording))
    assert not (root / "manifest.json").exists()


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2", 2**31])
def test_invalid_window_sizes(value):
    with pytest.raises(ConfigError, match="window_steps"):
        WindowPolicy(value)


@pytest.mark.parametrize("value", ["none", "Full", "", None, True, []])
def test_invalid_recording(value):
    with pytest.raises(ConfigError, match="recording"):
        WindowPolicy(recording=value)


def test_peak_observation_count_matches_real_windows_and_continuations():
    spec = synthetic_pair().worlds[0].simulation
    data = spec.to_dict()
    data["experiment"]["observation_times"] = sorted(
        set(timeline(spec).tolist() + [0.013, 0.0131, 0.0132])
    )
    spec = parse_spec(data)
    full = run(spec)
    for width in [1, 2, 3, 11, 100]:
        for cp in [None, full.checkpoint_at(0.137), full.final]:
            plan = plan_windows(spec, WindowPolicy(width), cp)
            parts = list(iter_windows(spec, WindowPolicy(width), cp))
            assert plan.max_observations == max(len(p.observations.times) for p in parts)


def test_small_window_budget_runs_and_restores_when_full_trace_is_refused(monkeypatch, tmp_path):
    data = short_spec("reaction_transport_pair", 2).to_dict()
    # Two windows of 11 steps fit (15,296 bytes), the 2,000-step trace does not.
    data["execution"].update(dt=0.001, max_trace_bytes=16000)
    spec = parse_spec(data)
    with pytest.raises(ConfigError, match="trace working storage"):
        run(spec)

    def forbidden(*args, **kwargs):
        raise AssertionError("A full timeline was requested")

    monkeypatch.setattr(runner, "timeline", forbidden)
    first = tmp_path / "first"
    write_windowed_run(first, spec, WindowPolicy(8, "checkpoints"), checkpoint_times=[1.0])
    saved = load_snapshot(first / "snapshots/step-0000001000")
    resumed = run_windowed(spec, WindowPolicy(11), saved.checkpoint)
    final = load_snapshot(first / "checkpoint_final")
    for a, b in zip(final.checkpoint.state, resumed.final.state, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("setting", ["window", "capacity", "observations", "steps"])
def test_resource_refusal_precedes_model_capacity_allocation(monkeypatch, setting):
    data = short_spec("reaction_transport_pair", 1).to_dict()
    data["execution"]["max_trace_bytes"] = 8000
    plan_windows(parse_spec(data), WindowPolicy(2))  # The control: it fits but for the setting.
    width = 10000 if setting == "window" else 2
    if setting == "window":
        data["execution"]["dt"] = 0.0001
    if setting == "capacity":
        data["execution"]["capacity"] = 1000000
    if setting == "observations":
        data["experiment"]["observation_times"] = np.linspace(0, 0.01, 200).tolist()
    if setting == "steps":
        data["execution"]["max_steps"] = 1
    spec = parse_spec(data)

    def forbidden(*args):
        raise AssertionError("Capacity allocation before resource refusal")

    monkeypatch.setattr(get_model(spec.model), "initial_values", forbidden)
    with pytest.raises(ConfigError, match="max_steps|max_trace_bytes"):
        plan_windows(spec, WindowPolicy(width))


@pytest.mark.parametrize("recording", ["full", "observations", "checkpoints"])
def test_observers_see_every_interval_even_when_not_recorded(monkeypatch, recording, tmp_path):
    """Each window hands the model's observers its accepted rows, whatever is recorded, so a check
    of the accepted intervals there (a model's own) misses none."""
    spec = short_spec("reaction_transport_chain", 0.041)
    data = spec.to_dict()
    data["experiment"]["observation_times"] = [0.0]
    spec = parse_spec(data)
    model = get_model(spec.model)
    original = model.observe_history
    intervals = []

    def checked(times, history, *args):
        assert all(len(values) == len(times) for values in history)
        intervals.extend(zip(times[:-1], times[1:], strict=True))
        return original(times, history, *args)

    monkeypatch.setattr(model, "observe_history", checked)
    write_windowed_run(tmp_path / "run", spec, WindowPolicy(2, recording))
    grid = timeline(spec)
    np.testing.assert_array_equal(intervals, np.column_stack((grid[:-1], grid[1:])))


def test_unrecorded_observer_failure_and_sink_failure_never_publish_complete(monkeypatch, tmp_path):
    spec = short_spec("reaction_transport_chain", 0.081)
    data = spec.to_dict()
    data["experiment"]["observation_times"] = [0.0]
    spec = parse_spec(data)
    model = get_model(spec.model)
    original = model.observe_history

    def checked(times, *args):
        if times[0] > 0:
            raise NumericalError("injected hidden interval failure")
        return original(times, *args)

    monkeypatch.setattr(model, "observe_history", checked)
    root = tmp_path / "failure"
    with pytest.raises(NumericalError, match="hidden interval"):
        write_windowed_run(root, spec, WindowPolicy(2, "checkpoints"))
    assert (root / "checkpoint_initial/manifest.json").exists()
    assert not (root / "manifest.json").exists()
    assert not (root / "checkpoint_final").exists()

    def failed_sink(window):
        raise OSError("injected sink failure")

    with pytest.raises(OSError, match="sink failure"):
        run_windowed(spec, WindowPolicy(2), sink=failed_sink)


@pytest.mark.parametrize("recording", ["full", "observations", "checkpoints"])
def test_index_payloads_selection_hashes_and_summary(recording, tmp_path):
    spec = synthetic_pair().worlds[0].simulation
    root = tmp_path / recording
    full = run(spec)
    summary = write_windowed_run(
        root, spec, WindowPolicy(2, recording), checkpoint_times=[0, 0.137, 1, 0.137]
    )
    assert summary["max_balance_error_fmol"] == full.max_balance_error
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["kind"] == "cells_windowed_run"
    assert len(manifest["files_sha256"]) == 7
    for name, checksum in manifest["files_sha256"].items():
        assert _sha256(root / name) == checksum
    accepted, observed, snapshots = [], [], 0
    for line in (root / "windows.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if entry["kind"] == "checkpoint":
            snapshots += 1
            for name in ("state", "manifest"):
                assert (
                    _sha256(
                        root / entry["path"] / ("state.npz" if name == "state" else "manifest.json")
                    )
                    == entry[f"{name}_sha256"]
                )
            load_snapshot(root / entry["path"])
        elif entry["path"]:
            assert _sha256(root / entry["path"]) == entry["sha256"]
            with np.load(root / entry["path"], allow_pickle=False) as arrays:
                if recording == "full":
                    accepted.extend(arrays["accepted_times"])
                else:
                    assert "accepted_times" not in arrays
                    assert not set(full.history._fields) & set(arrays.files)
                if "observation_times" in arrays:
                    observed.extend(arrays["observation_times"])
    assert snapshots == 3
    assert accepted == (full.times.tolist() if recording == "full" else [])
    assert observed == (full.observations.times.tolist() if recording != "checkpoints" else [])
    if recording == "checkpoints":
        assert not (root / "chunks").exists()
    final = load_snapshot(root / "checkpoint_final")
    for a, b in zip(final.checkpoint.state, full.final.state, strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ConfigError, match="already exists"):
        write_windowed_run(root, spec)


@pytest.mark.parametrize("time", [-1, True, float("nan"), 0.071, 2])
def test_invalid_checkpoint_request_leaves_no_output(time, tmp_path):
    with pytest.raises(ConfigError):
        write_windowed_run(
            tmp_path / "bad",
            synthetic_pair().worlds[0].simulation,
            WindowPolicy(2),
            checkpoint_times=[time],
        )
    assert not (tmp_path / "bad").exists()


def test_clock_validation_still_rejects_tampering_and_new_reducers_require_contract():
    spec = short_spec("reaction_transport_pair")
    cp = run(spec).final
    for changed in [
        replace(cp, time=cp.time - 0.001),
        replace(cp, step_index=True),
        replace(cp, event_index=99),
    ]:
        with pytest.raises(ConfigError):
            validate_checkpoint(spec, changed)
    with pytest.raises(ConfigError, match="reducers"):
        windows.merge_diagnostics({}, {"sum_work": 1.0})
    with pytest.raises(ConfigError, match="fields"):
        windows.merge_diagnostics({"max_error": 1.0}, {"max_new": 1.0})


def test_event_grid_slice_array_matches_scalar_across_extras_end_and_fine_windows(config_data):
    """Vectorized EventGrid.slice_array / windows matches scalar EventGrid[i] bit for bit
    across nominal runs, multiple adjacent/boundary extras, extreme float64 scales, non-multiple
    end_time, terminal continuations, and fine windows."""
    from tests.unit.test_fine_windows import block, network

    motionless(config_data)
    for scale in (float.fromhex("0x0.0000000000001p-1022"), 0.03, 2.0**400):
        raw = json.loads(json.dumps(config_data))
        end = 13.7 * scale
        raw["execution"]["dt"] = scale
        raw["experiment"].update(end_time=end, observation_times=[0.0, end])
        raw["experiment"]["contact"]["schedule"] = [
            {"time": float(t), "open_fractions": [0.0]}
            for t in sorted({0.0, 0.37 * scale, 2.13 * scale, 2.61 * scale, 13.25 * scale, end})
        ]
        grid = EventGrid(parse_spec(raw))
        scalar = np.fromiter((grid[i] for i in range(len(grid))), dtype=np.float64, count=len(grid))
        assert grid.slice_array(0, len(grid) - 1).tobytes() == scalar.tobytes()
        for width in (1, 3, 5, 64):
            for start in (0, 1, 2, len(grid) - 1):
                got = list(grid.windows(start, width))
                idx = start
                for chunk in got:
                    stop = min(idx + width, len(grid) - 1)
                    assert chunk.tobytes() == scalar[idx : stop + 1].tobytes()
                    idx = stop
                assert idx == len(grid) - 1
    fine = EventGrid(parse_spec(network(0.02, 1802.0, window=block(0.001, (1799.98, 1802.0)))))
    for start, stop in ((0, 50), (89990, 90030), (len(fine) - 40, len(fine) - 1)):
        expected = np.fromiter(
            (fine[i] for i in range(start, stop + 1)), dtype=np.float64, count=stop - start + 1
        )
        assert fine.slice_array(start, stop).tobytes() == expected.tobytes()
    with pytest.raises(IndexError):
        fine.slice_array(-2, -1)
    with pytest.raises(IndexError):
        fine.slice_array(0, len(fine))


def test_piecewise_control_table_parity_and_fail_closed_guards(monkeypatch):
    """PiecewiseControlTable matches control_values + zero-padding bit for bit on ndarray and
    NamedTuple controls and fails closed on monkeypatches and
    cells.operator.neutral_arrival_labels@1."""
    from cells.execution import schedule
    from tests.unit.test_neutral_labels_events import replaced_world
    from validation.tissue import bath_schedule_fixtures as bfx

    specs = [
        short_spec("reaction_transport_pair", 0.5),
        parse_spec(bfx.dosed_world()),
    ]
    for spec in specs:
        table = schedule.prepare_control_table(spec)
        assert table is not None
        grid = EventGrid(spec)
        width = 7
        for times in grid.windows(0, width):
            step_times = times[:-1]
            if not len(step_times):
                continue
            ref = schedule.control_values(spec, step_times)
            pad = width - len(step_times)
            ref_leaves = (ref,) if isinstance(ref, np.ndarray) else tuple(ref)
            ref_padded = tuple(
                np.pad(v, ((0, pad), *((0, 0) for _ in v.shape[1:]))) for v in ref_leaves
            )
            regime = table.single_regime_index(step_times)
            got = (
                table.constant_padded(regime, len(step_times), width)
                if regime is not None
                else table.slice_padded(step_times, width)
            )
            got_leaves = (got,) if isinstance(got, np.ndarray) else tuple(got)
            for a, b in zip(got_leaves, ref_padded, strict=True):
                assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
    # Fail closed on monkeypatched schedule.control_values.
    orig_cv = schedule.control_values
    monkeypatch.setattr(schedule, "control_values", lambda s, t: orig_cv(s, t))
    assert schedule.prepare_control_table(specs[0]) is None
    monkeypatch.undo()
    # Fail closed on cells.operator.neutral_arrival_labels@1.
    assert schedule.prepare_control_table(parse_spec(replaced_world())) is None
    # Mismatched window_execution.spec fails closed even on a 1-row terminal segment.
    from cells.execution.state import initialise

    cp0 = initialise(specs[0])
    with pytest.raises(ConfigError, match="Prepared window execution differs"):
        runner._run_segment(
            specs[0],
            cp0,
            np.array([0.0], dtype=np.float64),
            [],
            window_execution=runner._WindowExecution(specs[1], 7),
        )


def test_window_control_table_respects_remaining_max_trace_bytes_budget():
    """Finding 8 regression: a 4-step checkpoint window whose padded control table would exceed
    the remaining max_trace_bytes budget rejects the table BEFORE allocation and falls back to
    window-specific controls with exact 0-ULP parity on both initial run and late restart."""
    import tracemalloc

    from cells.execution import schedule
    from cells.execution.state import Checkpoint, initialise
    from cells.execution.windows import _plan_windows_metadata

    # 1. Exact 1-edge / edge_capacity=1024 / 1000-change / 2 MiB world: pre-check rejects before
    # allocating the 8,192,000-byte padded table on both initial run and late restart (step 996).
    raw_big = short_spec("reaction_transport_pair", 1.0).to_dict()
    raw_big["execution"].update(
        dt=0.001, edge_capacity=1024, max_trace_bytes=2 * 1024 * 1024, max_steps=2000
    )
    raw_big["experiment"].update(end_time=1.0, observation_times=[0.0, 1.0])
    raw_big["experiment"]["contact"]["schedule"] = [
        {"time": round(i * 0.001, 6), "open_fractions": [0.5 + 0.25 * (i % 2)]}
        for i in range(1000)
    ]
    spec_big = parse_spec(raw_big)
    pol = WindowPolicy(4, "checkpoints")
    meta_init = _plan_windows_metadata(spec_big, pol, energy_check=True)
    assert meta_init.estimated_working_bytes == 1_971_840 <= spec_big.execution.max_trace_bytes
    cp0_big = initialise(spec_big)
    cp996_big = Checkpoint(cp0_big.state, cp0_big.layout, 0.996, 996, 996)
    meta_late = _plan_windows_metadata(spec_big, pol, checkpoint=cp996_big, energy_check=True)
    for meta, cp_item in ((meta_init, cp0_big), (meta_late, cp996_big)):
        remaining = spec_big.execution.max_trace_bytes - meta.estimated_working_bytes
        tracemalloc.start()
        try:
            table = schedule.prepare_control_table(spec_big, max_bytes=remaining)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert table is None and peak_bytes < 10_000
        we = runner._WindowExecution(spec_big, 4, control_table_budget=remaining)
        runner._bind_window_execution(we, spec_big, cp_item)
        assert we.control_table is None and we.max_const_dev_controls == 0

    # 2. Live compiled iter_windows initial run & late restart under tight remaining budget:
    # falls back cleanly (control_table=None) with exact 0-ULP parity against roomy table path.
    raw_hi = short_spec("reaction_transport_pair", 0.06).to_dict()
    raw_hi["execution"].update(
        dt=0.001, edge_capacity=32, max_trace_bytes=128 * 1024 * 1024, max_steps=200
    )
    raw_hi["experiment"].update(end_time=0.06, observation_times=[0.0, 0.06])
    raw_hi["experiment"]["contact"]["schedule"] = [
        {"time": round(i * 0.001, 6), "open_fractions": [0.5 + 0.25 * (i % 2)]}
        for i in range(60)
    ]
    spec_hi = parse_spec(raw_hi)
    est = plan_windows(spec_hi, pol).estimated_working_bytes
    raw_lo = short_spec("reaction_transport_pair", 0.06).to_dict()
    raw_lo["execution"].update(
        dt=0.001, edge_capacity=32, max_trace_bytes=est + 4096, max_steps=200
    )
    raw_lo["experiment"] = raw_hi["experiment"]
    spec_lo = parse_spec(raw_lo)
    # One roomy-budget run compiles once and gives reference window 0 and late window (steps 56..60).
    it_hi = iter_windows(spec_hi, pol)
    try:
        hi_windows = []
        for idx, w in enumerate(it_hi):
            if idx == 0:
                assert it_hi.gi_frame.f_locals["execution"].control_table is not None
            hi_windows.append(w)
    finally:
        it_hi.close()
    cp56 = hi_windows[-2].final
    assert cp56.step_index == 56
    for cp, ref_win in ((None, hi_windows[0]), (cp56, hi_windows[-1])):
        it_lo = iter_windows(spec_lo, pol, checkpoint=cp)
        try:
            w_lo = next(it_lo)
            exec_lo = it_lo.gi_frame.f_locals["execution"]
            assert exec_lo.control_table is None and not exec_lo.const_dev_controls
        finally:
            it_lo.close()
        for a, b in zip(w_lo.final.state, ref_win.final.state, strict=True):
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def test_window_bath_schedule_avoids_full_history_allocation(monkeypatch):
    """Finding 8 regression: a 2,000-change, 4-species, extracellular_capacity=32 bath-schedule
    world under an 800,000 B max_trace_bytes budget must never allocate a (2000, 4, 32) = 2,048,000 B
    temporary during 1-row estimation or 4-step uncached iter_windows, while preserving 0-ULP parity."""
    import tracemalloc

    from cells.execution import schedule
    from cells.execution.windows import _plan_windows_metadata
    from cells.operators import bath_schedule as bath_op
    from validation.tissue import bath_schedule_fixtures as bfx

    units = {**bfx.CARGO, **bfx.SALTS}
    events = [
        (round(i * 1e-3, 6), ["bath"], {"cargo": 5e-4 if (i % 2) else 2.5e-4})
        for i in range(1, 2000)
    ]
    raw_tight = bfx.with_bath_schedule(bfx.dosed_world(dt=1e-3, end=2.0), ("bath",), units, events)
    raw_tight["execution"].update(extracellular_capacity=32, max_trace_bytes=800_000, max_steps=4000)
    raw_tight["experiment"]["observation_times"] = [0.0, 2.0]
    spec_tight = parse_spec(raw_tight)
    assert len(spec_tight.experiment.changes) == 2000
    assert len(spec_tight.model.species_ids) == 4
    assert spec_tight.execution.extracellular_capacity == 32

    raw_roomy = bfx.with_bath_schedule(bfx.dosed_world(dt=1e-3, end=2.0), ("bath",), units, events)
    raw_roomy["execution"].update(
        extracellular_capacity=32, max_trace_bytes=32 * 1024 * 1024, max_steps=4000
    )
    raw_roomy["experiment"]["observation_times"] = [0.0, 2.0]
    spec_roomy = parse_spec(raw_roomy)

    pol = WindowPolicy(4, "checkpoints")
    meta = _plan_windows_metadata(spec_tight, pol, energy_check=True)
    assert meta.estimated_working_bytes <= spec_tight.execution.max_trace_bytes
    remaining = spec_tight.execution.max_trace_bytes - meta.estimated_working_bytes

    # Record every numpy.zeros allocation shape & size (detecting any 2 MB (2000, 4, 32) expansion).
    real_zeros = np.zeros
    allocs: list[tuple[tuple[int, ...], int]] = []

    def _tracked_zeros(shape, dtype=float, *args, **kwargs):
        arr = real_zeros(shape, dtype=dtype, *args, **kwargs)
        allocs.append((tuple(arr.shape), int(arr.nbytes)))
        return arr

    # 1. Pre-allocation budget check, 1-row estimation, and 4-row direct controls stay well < 800 KB.
    monkeypatch.setattr(bath_op.np, "zeros", _tracked_zeros)
    tracemalloc.start()
    try:
        table_tight = schedule.prepare_control_table(spec_tight, max_bytes=remaining)
        c1 = schedule.control_values(spec_tight, [0.0])
        c4 = schedule.control_values(spec_tight, [0.0, 1e-3, 2e-3, 3e-3])
        _, peak_est_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert table_tight is None
    assert (1, 4, 32) in [shp for shp, _ in allocs]
    assert (4, 4, 32) in [shp for shp, _ in allocs]
    assert (2000, 4, 32) not in [shp for shp, _ in allocs]
    assert max(nb for _, nb in allocs) == 4 * 4 * 32 * 8  # 4,096 B, never 2,048,000 B
    assert peak_est_bytes < spec_tight.execution.max_trace_bytes

    # 2. Live 4-step uncached iter_windows never allocates a full-history temporary & matches 0-ULP.
    allocs.clear()
    it_tight = iter_windows(spec_tight, pol)
    try:
        w_tight = next(it_tight)
        exec_tight = it_tight.gi_frame.f_locals["execution"]
        assert exec_tight.control_table is None and not exec_tight.const_dev_controls
    finally:
        it_tight.close()
    assert max(nb for _, nb in allocs) < spec_tight.execution.max_trace_bytes
    padded_bath_shapes = [shp for shp, _ in allocs if len(shp) == 3 and shp[1:] == (4, 32)]
    assert (4, 4, 32) in padded_bath_shapes
    assert (2000, 4, 32) not in padded_bath_shapes
    assert max(nb for shp, nb in allocs if len(shp) == 3 and shp[1:] == (4, 32)) == 4 * 4 * 32 * 8

    # Restore uninstrumented numpy.zeros and compare 0-ULP parity against roomy control-table path.
    monkeypatch.undo()
    table_roomy = schedule.prepare_control_table(
        spec_roomy, max_bytes=spec_roomy.execution.max_trace_bytes
    )
    assert table_roomy is not None
    ref_c1 = table_roomy.slice_padded(np.array([0.0], dtype=np.float64), 1)
    ref_c4 = table_roomy.slice_padded(np.array([0.0, 1e-3, 2e-3, 3e-3], dtype=np.float64), 4)
    for a, b in zip(c1, ref_c1, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    for a, b in zip(c4, ref_c4, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()

    it_roomy = iter_windows(spec_roomy, pol)
    try:
        w_roomy = next(it_roomy)
        assert it_roomy.gi_frame.f_locals["execution"].control_table is not None
    finally:
        it_roomy.close()
    for a, b in zip(w_tight.final.state, w_roomy.final.state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()

    # 3. BufferedScheduledBathComposition with decimal timestamps (snapped by applied_definition):
    # parse_spec, _plan_windows_metadata, and refuse_unmeasured_steps (including 2,000 completely
    # distinct states) must never allocate (2000, S, 32) or pass all 2,000 states in one batch.
    import math

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import proton_buffer
    from tests.unit.test_bath_schedule import _buffered_bath_base, _total_h_mM

    buf_base = _buffered_bath_base(dt=1e-3, end_time=2.0)
    bath_id = buf_base["model"]["extracellular"][0]["id"]
    h70, h695, h705 = _total_h_mM(7.0), _total_h_mM(6.95), _total_h_mM(7.05)
    buf_events = [
        (round(i * 1e-3, 6), [bath_id], {"HM": (h695 - h70) if (i % 2) else (h705 - h70)})
        for i in range(1, 2000)
    ]
    raw_buf = bfx.with_bath_schedule(
        cs.frozen_definition(buf_base), [bath_id], {"HM": {"H": 1, "M": 1}}, buf_events
    )
    raw_buf["execution"].update(
        capacity=1,
        membrane_capacity=1,
        edge_capacity=0,
        channel_capacity=0,
        extracellular_capacity=32,
        max_trace_bytes=1_600_000,
        max_steps=4000,
    )
    raw_buf["experiment"]["observation_times"] = [0.0, 2.0]
    n_sp_buf = len(raw_buf["model"]["species"])

    real_eval = proton_buffer.evaluate_held_bath_targets
    real_ones = np.ones
    eval_lens: list[int] = []
    buf_allocs: list[tuple[tuple[int, ...], int]] = []

    def _tracked_eval(spec_arg, outside_list):
        eval_lens.append(len(outside_list))
        return real_eval(spec_arg, outside_list)

    def _tracked_ones(shape, dtype=float, *args, **kwargs):
        arr = real_ones(shape, dtype=dtype, *args, **kwargs)
        buf_allocs.append((tuple(arr.shape), int(arr.nbytes)))
        return arr

    monkeypatch.setattr(proton_buffer, "evaluate_held_bath_targets", _tracked_eval)
    monkeypatch.setattr(proton_buffer.np, "ones", _tracked_ones)
    spec_buf = parse_spec(raw_buf)
    meta_buf = _plan_windows_metadata(spec_buf, pol, energy_check=True)
    assert meta_buf.declared is not None  # Decimal timestamps triggered applied_definition re-parse.
    rem_buf = spec_buf.execution.max_trace_bytes - meta_buf.estimated_working_bytes
    assert rem_buf > 0
    assert schedule.prepare_control_table(spec_buf, max_bytes=rem_buf) is None
    bc4 = schedule.control_values(spec_buf, [0.0, 1e-3, 2e-3, 3e-3])
    assert max(eval_lens) <= 32
    assert (2000, n_sp_buf, 32) not in [shp for shp, _ in buf_allocs]
    assert not [shp for shp, _ in buf_allocs if len(shp) == 3 and shp[1:] == (n_sp_buf, 32) and shp[0] > 32]

    # Distinct-state buffered schedule: peak temporary allocation in refuse_unmeasured_steps < 256 KB.
    ((_, buf_decl, buf_sched),) = [e for e in cs.entries(spec_buf) if e[0].LAW_ID == bath_op.LAW_ID]
    ids_buf = list(spec_buf.model.species_ids)
    h_idx, m_idx = ids_buf.index("H"), ids_buf.index("M")
    v_bath = float(spec_buf.model.extracellular[0].volume_pL)
    decl_amt = buf_sched.held[0][0][1]
    distinct_series = [(0.0, decl_amt)]
    for i in range(1, 2000):
        delta_fmol = (_total_h_mM(7.0 + 0.08 * math.sin(0.013 * i) + 1e-6 * i) - h70) * v_bath
        amt = list(decl_amt)
        amt[h_idx] += delta_fmol
        amt[m_idx] += delta_fmol
        distinct_series.append((round(i * 1e-3, 6), tuple(amt)))
    distinct_sched = replace(buf_sched, held=(tuple(distinct_series),))
    eval_lens.clear()
    buf_allocs.clear()
    tracemalloc.start()
    try:
        bath_op.refuse_unmeasured_steps(spec_buf, buf_decl, distinct_sched)
        _, peak_refuse_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_refuse_bytes < 256 * 1024
    assert max(eval_lens) <= 32
    assert not [shp for shp, _ in buf_allocs if len(shp) == 3 and shp[1:] == (n_sp_buf, 32) and shp[0] > 32]

    # Chunk-boundary refusal parity: oversized pH step right across a chunk boundary still refuses.
    bad_series = list(distinct_series)
    bad_amt = list(decl_amt)
    bad_delta = (_total_h_mM(5.0) - h70) * v_bath
    bad_amt[h_idx] += bad_delta
    bad_amt[m_idx] += bad_delta
    bad_series[19] = (bad_series[19][0], tuple(bad_amt))
    with pytest.raises(ConfigError, match="buffered_proton"):
        bath_op.refuse_unmeasured_steps(spec_buf, buf_decl, replace(buf_sched, held=(tuple(bad_series),)))

    monkeypatch.undo()
    raw_buf_roomy = json.loads(json.dumps(raw_buf))
    raw_buf_roomy["execution"]["max_trace_bytes"] = 64 * 1024 * 1024
    spec_buf_roomy = parse_spec(raw_buf_roomy)
    tbl_buf_roomy = schedule.prepare_control_table(
        spec_buf_roomy, max_bytes=spec_buf_roomy.execution.max_trace_bytes
    )
    assert tbl_buf_roomy is not None
    ref_bc4 = tbl_buf_roomy.slice_padded(np.array([0.0, 1e-3, 2e-3, 3e-3], dtype=np.float64), 4)
    for a, b in zip(bc4, ref_bc4, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()

