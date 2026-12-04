"""Vectorized worlds (execution/vector_windows.py) against independent single-world runs.

A batch of heterogeneous resolved-pump worlds must reproduce each world's own
windowed run. With default XLA flags, the vmapped program is compiled
differently from the scalar one (algebraic rewrites and fused multiply-adds),
so states agree to a few ulp; test_vector_windows_bitwise.py shows that with
those passes disabled in both the batch is bitwise identical. Injected
failures stop both paths at the same step, and restart, the ensemble option and
pause/resume keep their guarantees.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.definitions.specs import parse_spec
from cells.execution.batch import BatchSpec, WorldSpec
from cells.execution.batch_windows import run_batch_windowed
from cells.execution.errors import NumericalError, message_head
from cells.execution.grid import EventGrid
from cells.execution.schedule import control_values
from cells.execution.state import initialise
from cells.execution.vector_windows import (
    WorldCheckError,
    held_controls,
    iter_vector_windows,
    run_vector_windowed,
)
from cells.execution.windows import WindowPolicy, run_windowed
from cells.models import surface_pump
from cells.numerics import surface_imex as imex
from cells.records.batch_io import load_batch_snapshot, write_batch_snapshot
from validation.tissue import surface_pump_fixtures, surface_pump_v2_fixtures

POLICY = WindowPolicy(5, "checkpoints")
CHANGE = 0.0005  # A world-specific pump schedule change used to inject faults.


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


def definition(fixtures=surface_pump_fixtures, arm="release", *, scale=1.0, change=None):
    raw = fixtures.definition(arm, solver=imex.ARS222_ID)
    raw["experiment"]["end_time"] = 0.0012
    raw["experiment"]["observation_times"] = [0.0, 0.0007, 0.0012]
    for membrane in raw["model"]["membranes"]:
        membrane["pump"]["capacity_fmol_per_s"] *= scale
    if change is not None:
        for control in raw["experiment"]["pump_controls"]:
            held = control["schedule"][-1]["availability"]
            control["schedule"] = [dict(time=0.0, availability=held), dict(time=CHANGE, **change)]
    return parse_spec(raw)


def cohort(specs):
    worlds = tuple(WorldSpec(i + 1, s) for i, s in enumerate(specs))
    return BatchSpec(worlds, len(worlds), 10**6, 2**31)


def heterogeneous(fixtures=surface_pump_fixtures, arm="release", worlds=3):
    return cohort([definition(fixtures, arm, scale=1 + 0.1 * i) for i in range(worlds)])


def close(a, b, rtol=1e-12):
    """Per field: |a - b| <= rtol * max|b| (a few ulp of accumulated rounding)."""
    for name, x, y in zip(type(b)._fields, a, b, strict=True):
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape, name
        assert np.max(np.abs(x - y), initial=0) <= rtol * np.max(np.abs(y), initial=0), name


@pytest.fixture(scope="module")
def references():
    """Each world's own windowed run with its observations, and the batch."""
    result = {}
    for name, fixtures, arm, worlds in (
        ("@1", surface_pump_fixtures, "release", 3),
        ("@2", surface_pump_v2_fixtures, "clamped", 2),
    ):
        spec = heterogeneous(fixtures, arm, worlds)
        scalar = {}
        for world in spec.worlds:
            seen = []
            final = run_windowed(world.simulation, POLICY, sink=lambda w, seen=seen: seen.append(w))
            scalar[world.world_id] = final, seen
        windows = []
        result[name] = spec, scalar, run_vector_windowed(spec, POLICY, sink=windows.append), windows
    return result


@pytest.mark.parametrize("name", ["@1", "@2"])
def test_batch_reproduces_independent_worlds_within_rounding(name, references):
    spec, scalar, batch, windows = references[name]
    assert batch.resources["mapping"] == "cells.execution.vmap_device_checks@1"
    for world in spec.worlds:
        own, seen = scalar[world.world_id]
        vector = batch.worlds[world.world_id]
        assert vector.final.step_index == own.final.step_index
        assert vector.final.time == own.final.time
        assert vector.final.event_index == own.final.event_index
        close(vector.final.state, own.final.state)
        assert vector.resources["windows"] == own.resources["windows"]
        assert vector.resources["validated_observations"] == own.resources["validated_observations"]
        observed = [
            w.observations[world.world_id] for w in windows if world.world_id in w.observations
        ]
        expected = [w.observations for w in seen if len(w.observations.times)]
        assert len(observed) == len(expected)
        for a, b in zip(observed, expected, strict=True):
            np.testing.assert_array_equal(a.times, b.times)
            assert np.max(np.abs(a.membrane_voltage_V - b.membrane_voltage_V)) <= 1e-13
        # Row-by-row agreement is tests/unit/test_surface_pump_device_checks.py;
        # here the merged maxima: the energy residual is a truncation quantity.
        assert vector.diagnostics.keys() == own.diagnostics.keys()
        for key in ("max_energy_balance_error_pJ", "max_energy_balance_relative"):
            value = own.diagnostics[key]
            assert abs(vector.diagnostics[key] - value) <= 1e-9 * value + 1e-15, key
        assert vector.diagnostics["max_global_charge_bound_ratio"] < 0.1


def test_held_controls_equal_per_step_controls():
    spec = definition(change=dict(availability=0.25))
    grid = EventGrid(spec)
    times = np.array([grid[i] for i in range(len(grid))])
    table, index = held_controls(spec, times, 4)
    expected = control_values(spec, times[:-1])
    for a, b in zip(table, expected, strict=True):
        np.testing.assert_array_equal(np.asarray(a)[index], b)
    with pytest.raises(ValueError, match="more control segments"):
        held_controls(spec, times, 1)


def corrupted_step(kind):
    original = surface_pump.checked_step

    def step(state, dt, control, p, active):
        updated, ok = original(state, dt, control, p, active)
        bad = control.pump[0] == 0.5
        if kind == "refuse":
            return jax.tree.map(lambda a, b: jnp.where(bad, a, b), state, updated), ok & ~bad
        supplied = updated.reservoir_supplied + jnp.where(bad & p.reservoir, 1e-6, 0.0)
        return updated._replace(reservoir_supplied=supplied), ok

    return step


def host_first_failure(spec, step):
    """The first row that the host checks refuse on a trajectory of ``step``."""
    grid = EventGrid(spec)
    times = np.array([grid[i] for i in range(len(grid))])
    controls = control_values(spec, times[:-1])
    start = initialise(spec)
    layout = type(start.layout)(*(np.asarray(v) for v in start.layout))
    advance = jax.jit(step)
    rows, state = [start.state], start.state
    for i in range(len(times) - 1):
        control = type(controls)(*(v[i] for v in controls))
        state, ok = advance(state, times[i + 1] - times[i], control, layout, layout.active)
        if not bool(ok):
            return i + 1, "refused"
        rows.append(state)
        history = surface_pump.STATE_TYPE(
            *(np.stack([np.asarray(r[k]) for r in rows]) for k in range(len(state)))
        )
        try:
            surface_pump.check_values(history, spec)
        except NumericalError as error:
            return i + 1, str(error)
    return None, None


@pytest.mark.parametrize("kind", ["ledger", "refuse"])
def test_injected_failure_stops_both_paths_at_the_same_step(kind, monkeypatch):
    specs = [
        definition(surface_pump_fixtures, "clamped"),
        definition(surface_pump_fixtures, "clamped", change=dict(availability=0.5)),
        definition(surface_pump_fixtures, "clamped", scale=1.1),
    ]
    spec = cohort(specs)
    step = corrupted_step(kind)
    row, message = host_first_failure(specs[1], step)
    grid = EventGrid(specs[1])
    assert row == grid.exact_index(CHANGE) + 1
    monkeypatch.setattr(surface_pump, "checked_step", step)
    with pytest.raises(WorldCheckError) as caught:
        run_vector_windowed(spec, POLICY)
    error = caught.value
    assert error.world_id == 2 and error.step_index == row
    assert error.time_interval == (grid[row - 1], grid[row])
    with pytest.raises(NumericalError) as sequential:
        run_batch_windowed(spec, POLICY)
    if kind == "refuse":
        assert error.checks == ("step",)
        interval = f"[{grid[row - 1]}, {grid[row]}]"
        assert f"World 2: numerical failure on {interval}" in str(sequential.value)
        assert f"World 2: numerical failure on {interval}" in str(error)
    else:  # The first failed check in host order is the host's failure.
        head = message_head(message)  # FR-54, item 2: the host's stop adds M1's clause.
        assert surface_pump.device_failure_message(error.checks[0]) == head
        assert str(sequential.value).startswith(f"World 2: {head}")
        assert str(error).startswith(f"World 2: {head}")
        assert f"at accepted time {grid[row]}; vectorized batch refused" in str(error)


def test_restart_from_a_window_checkpoint_is_bitwise(tmp_path, references):
    spec, _, uninterrupted, _ = references["@1"]
    windows = iter_vector_windows(spec, POLICY)
    checkpoints = dict(next(windows).checkpoints)  # Resume with the same window shape.
    windows.close()
    write_batch_snapshot(tmp_path / "cohort", spec, checkpoints)
    saved = load_batch_snapshot(tmp_path / "cohort")
    resumed = run_vector_windowed(saved.spec, POLICY, checkpoints=saved.checkpoints)
    for identity, world in resumed.worlds.items():
        assert world.final.step_index == uninterrupted.worlds[identity].final.step_index
        for a, b in zip(world.final.state, uninterrupted.worlds[identity].final.state, strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def ionic_definition(**extra):
    simulation = definition(surface_pump_fixtures, "release").to_dict()
    return (
        dict(model="cells.model.ionic_worlds@1", simulation=simulation, worlds=3, window_steps=5)
        | extra
    )


def test_ionic_option_is_explicit_and_keeps_default_fingerprints():
    from cells.ensemble import ionic

    default = ionic.parse_spec(ionic_definition())
    assert "world_batching" not in default.to_dict()
    assert (
        default.fingerprint
        == ionic.parse_spec(ionic_definition(world_batching="lax_map")).fingerprint
    )
    vector = ionic.parse_spec(ionic_definition(world_batching="vmap"))
    assert vector.to_dict()["world_batching"] == "vmap"
    assert ionic.parse_spec(vector.to_dict()) == vector
    assert vector.fingerprint != default.fingerprint
    with pytest.raises(ValueError, match="world_batching"):
        ionic.parse_spec(ionic_definition(world_batching="pmap"))
    tissue = surface_pump_fixtures.reduction(
        "release"
    )  # cells.model.resolved_tissue@2: no device checks
    with pytest.raises(ValueError, match="device checks"):
        ionic.parse_spec(
            dict(
                model="cells.model.ionic_worlds@1",
                simulation=tissue,
                worlds=2,
                world_batching="vmap",
            )
        )


def test_ionic_vmap_pause_and_resume_is_bitwise(tmp_path):
    from cells.ensemble import ionic

    spec = ionic.parse_spec(ionic_definition(world_batching="vmap"))
    complete, report = ionic.run(spec, backend="cpu")
    steps = len(EventGrid(spec.simulation)) - 1
    assert report["world_batching"] == "vmap" and report["integrated_world_steps"] == 3 * steps
    reference, _ = ionic.run(ionic.parse_spec(ionic_definition()), backend="cpu")
    for identity, checkpoint in complete.items():
        close(checkpoint.state, reference[identity].state)

    class Pause(Exception):
        pass

    saved = {}

    def pause(chunk, current, _):
        saved.update(current)
        if chunk == 1:
            raise Pause

    with pytest.raises(Pause):
        ionic.run(spec, backend="cpu", callback=pause)
    kind = jax.devices("cpu")[0].device_kind
    execution = dict(backend="cpu", device_index=0, device_kind=kind)
    ionic.write_checkpoint(tmp_path / "paused", spec, saved, execution=execution)
    loaded, state, _ = ionic.load_checkpoint(tmp_path / "paused", backend="cpu")
    assert loaded == spec
    resumed, _ = ionic.run(loaded, backend="cpu", state=state)
    for identity, checkpoint in resumed.items():
        assert checkpoint.step_index == complete[identity].step_index
        for a, b in zip(checkpoint.state, complete[identity].state, strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    # The same checkpoint, written on another kind of device, is refused.
    manifest = tmp_path / "paused/manifest.json"
    record = json.loads(manifest.read_text())
    record["execution"]["device_kind"] = f"another than {kind}"
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="device kind changed"):
        ionic.load_checkpoint(tmp_path / "paused", backend="cpu")


def test_preflight_avoids_redundant_parse_and_preserves_refusals(monkeypatch):
    """Host-only regression: already-parsed SimulationSpecs take zero to_dict() -> parse_spec()
    round-trips in cohort_limits / plan_vector_windows, raw dicts still parse via parse_batch,
    and invalid or mismatched specs raise identical ConfigError refusals."""
    from dataclasses import replace

    from cells.definitions import specs as specs_mod
    from cells.definitions.specs import ConfigError, SimulationSpec
    from cells.execution import batch as batch_mod
    from cells.execution import windows as windows_mod
    from cells.execution.vector_windows import cohort_limits, plan_vector_windows

    hetero = heterogeneous(worlds=3)
    sim0 = hetero.worlds[0].simulation
    replicas = cohort([sim0, sim0, sim0])
    v2_sim = definition(surface_pump_v2_fixtures, "clamped")

    # Raw dict still parses through parse_batch -> parse_spec and round-trips identically.
    raw_batch = hetero.to_dict()
    parsed_calls = []
    real_parse_spec = batch_mod.parse_spec

    def counted_parse_spec(data):
        parsed_calls.append(1)
        return real_parse_spec(data)

    with monkeypatch.context() as patch:
        patch.setattr(batch_mod, "parse_spec", counted_parse_spec)
        reparsed = batch_mod.parse_batch(raw_batch)
    assert len(parsed_calls) == 3 and reparsed == hetero

    # Already-parsed SimulationSpecs must trigger zero parse_spec / parse_batch / to_dict calls.
    assert specs_mod.is_parsed_spec(sim0) and specs_mod.is_parsed_spec(v2_sim)
    assert not specs_mod.is_parsed_spec(replace(sim0, execution=sim0.execution))

    def forbidden(*args, **kwargs):
        pytest.fail("Redundant to_dict() / parse_spec() / parse_batch() during vector preflight")

    with monkeypatch.context() as patch:
        patch.setattr(specs_mod, "parse_spec", forbidden)
        patch.setattr(batch_mod, "parse_spec", forbidden)
        patch.setattr(windows_mod, "parse_spec", forbidden)
        patch.setattr(batch_mod, "parse_batch", forbidden)
        patch.setattr(SimulationSpec, "to_dict", forbidden)

        for spec in (hetero, replicas):
            limited, bound = cohort_limits(spec)
            assert limited == spec and bound > 0
            plan = plan_vector_windows(spec, POLICY)
            assert plan.spec == spec and len(plan.worlds) == 3

        # Batch-level refusals on genuine parsed specs still avoid redundant parses.
        mixed_family = cohort([sim0, v2_sim])
        dup_hetero = replace(
            hetero,
            worlds=(hetero.worlds[0], replace(hetero.worlds[1], world_id=1), hetero.worlds[2]),
        )
        dup_replicas = replace(
            replicas,
            worlds=(
                replicas.worlds[0],
                replace(replicas.worlds[1], world_id=1),
                replicas.worlds[2],
            ),
        )
        for bad, policy, pattern in (
            (raw_batch, POLICY, "Expected a BatchSpec"),
            (mixed_family, POLICY, "A batch requires one model family"),
            (dup_hetero, POLICY, "World IDs must be distinct"),
            (dup_replicas, POLICY, "World IDs must be distinct"),
            (replace(hetero, mapping="vmap"), POLICY, "mapping='lax_map'"),
            (replace(hetero, max_worlds=0), POLICY, "max_worlds"),
            (hetero, WindowPolicy(5, "checkpoints", "device"), "scalar windowed path only"),
        ):
            with pytest.raises(ConfigError, match=pattern):
                plan_vector_windows(bad, policy)

    # Mutated (dataclasses.replace) specs fall back fail-closed to parse_spec(spec.to_dict()),
    # preserving every model-specific invariant and canonicalization (B1-B5).
    mismatched_cap = cohort(
        [
            sim0,
            replace(sim0, execution=replace(sim0.execution, capacity=sim0.execution.capacity + 1)),
        ]
    )
    bad_dt = cohort([replace(sim0, execution=replace(sim0.execution, dt=-1.0))])
    undersized_cap = cohort([replace(sim0, execution=replace(sim0.execution, capacity=1))])
    bad_obs = cohort(
        [replace(sim0, experiment=replace(sim0.experiment, observation_times=(0.001, 0.0005)))]
    )
    no_jit = cohort([replace(sim0, execution=replace(sim0.execution, jit=False))])
    bad_solver = cohort([replace(sim0, execution=replace(sim0.execution, solver="bogus"))])
    bad_temp = cohort([replace(sim0, model=replace(sim0.model, temperature_K=50.0))])
    bad_horizon = replace(
        sim0,
        experiment=replace(
            sim0.experiment,
            end_time=1e-6,
            observation_times=(0.0, 1e-6),
        ),
    )
    from cells.definitions.fine_window_spec import METHOD_ID as FINE_METHOD
    from cells.definitions.fine_window_spec import FineWindow, FineWindows

    bad_fine_win = replace(
        sim0,
        fine_windows=FineWindows(
            FINE_METHOD, sim0.execution.dt / 2, (FineWindow(0.0, sim0.execution.dt),)
        ),
    )

    for bad, pattern in (
        (mismatched_cap, "A batch requires equal capacity"),
        (bad_dt, "dt must be finite and positive"),
        (undersized_cap, r"capacity must be an integer in \[2"),
        (bad_obs, "Observations must increase within the horizon"),
        (no_jit, "Vectorized worlds require JIT execution"),
        (bad_solver, "solver|IMEX|rk4"),
        (bad_temp, "temperature|200|400"),
        (cohort([bad_fine_win]), "fine_windows"),
    ):
        with pytest.raises(ConfigError, match=pattern):
            plan_vector_windows(bad, POLICY)

    # B1: shortening end_time below an existing event refuses fail-closed in plan_windows.
    if getattr(sim0.experiment, "changes", ()):
        with pytest.raises(ConfigError):
            windows_mod.plan_windows(bad_horizon, WindowPolicy(5))
    # B2: attaching fine_windows to an unadmitted @1 model refuses fail-closed in plan_windows.
    with pytest.raises(ConfigError, match="fine_windows"):
        windows_mod.plan_windows(bad_fine_win, WindowPolicy(5))

    # B5: unnormalized list observation_times on a mutated spec is canonicalized back to a tuple.
    list_obs = replace(
        sim0,
        experiment=replace(
            sim0.experiment, observation_times=list(sim0.experiment.observation_times)
        ),
    )
    canonical = windows_mod._validate_simulation_spec(list_obs)
    assert type(canonical.experiment.observation_times) is tuple
    assert specs_mod.is_parsed_spec(canonical)
