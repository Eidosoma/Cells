"""The scalar windows' device row check program and its admission (execution/row_checks.py).

docs/WINDOW_DEVICE_CHECKS_DESIGN.md §9.3. A stub model's device checks see exactly the rows
the host check sees: row 0 (the window's start, its own predecessor), then each real row with
its predecessor and its global step count; slots past the window's real steps never count.
The decision hands a window to the host on any failed check or any ratio above the band,
NaN included. Device mode is refused, fail-closed, wherever it cannot serve: a run that is not
compiled, a model without device checks or margins, a model whose device diagnostics are not
its host diagnostics, the batch and vector paths, and from the CLI. It is also refused where
it is not yet qualified: a GPU backend and a composition with a live retiring operator.
"""

import json
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.execution import row_checks
from cells.execution.batch import BatchSpec, WorldSpec
from cells.execution.batch_windows import plan_batch_windows
from cells.execution.vector_windows import plan_vector_windows
from cells.execution.windows import WindowPolicy, iter_windows, plan_windows
from cells.models import surface_pump
from cells.numerics import surface_imex as imex
from tests.integration.test_cli import cli
from validation.tissue import surface_pump_fixtures

WIDTH, FIRST_STEP, PADDING = 8, 100, 999.0
CHECKS = ("domain", "chain", "dissipation")  # The stub's checks: (marked, chain, unused).


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


class Row(NamedTuple):
    x: object  # [1] the row's index in its window (row 0: the start)
    bad: object  # [1] nonzero marks a failing row


class Parameters(NamedTuple):
    scale: object


def stub_checks(previous, row, p, constants, steps, *, margins=False):
    """Fails "domain" on a marked row and "chain" when previous is neither the row itself
    (row 0) nor the row before it; reports the row's index and step count; one ledger."""
    x, before = row.x[0], previous.x[0]
    failed = jnp.stack([row.bad[0] > 0, (before != x) & (before != x - 1), jnp.asarray(False)])
    values = jnp.stack([x, steps.astype(x.dtype)])
    if margins:
        return failed, values, jnp.stack([x * p.scale])
    return failed, values


def window(count, *, start_bad=0.0, marked=(), broken=()):
    """A start row and a full-width history: real rows 1..count, padding beyond them that
    would fail both checks if it were read."""
    x = np.where(np.arange(1, WIDTH + 1) <= count, np.arange(1, WIDTH + 1), PADDING)
    bad = np.where(np.arange(1, WIDTH + 1) <= count, 0.0, 1.0)
    for k in marked:
        bad[k - 1] = 1.0
    for k in broken:
        x[k - 1] = 7.5  # Neither its predecessor's successor nor its own predecessor.
    start = Row(jnp.zeros(1), jnp.full(1, start_bad))
    return start, Row(jnp.asarray(x)[:, None], jnp.asarray(bad)[:, None])


def summary(count, **plants):
    start, history = window(count, **plants)
    out = row_checks._compiled_window_checks(
        start,
        history,
        np.int64(count),
        np.int64(FIRST_STEP),
        Parameters(jnp.asarray(0.1)),
        None,
        checks=stub_checks,
    )
    return row_checks.Summary(*(np.asarray(v) for v in out))


@pytest.mark.parametrize("count", [0, 1, 5, WIDTH])
def test_the_program_reads_row_zero_and_each_real_row_with_its_predecessor_and_steps(count):
    s = summary(count)
    assert s.first.tolist() == [-1, -1, -1]  # The padding fails both checks: never read.
    assert s.maxima.tolist() == [count, FIRST_STEP + count]
    assert s.ratios.tolist() == [pytest.approx(0.1 * count)]


def test_window_checks_skips_padding_slots_and_matches_masked_scan_bitwise():
    """Item 5 #4: _window_checks skips checks() past count and matches a masked scan bitwise."""
    seen_indices: list[int] = []

    def recording_checks(previous, row, p, constants, steps, *, margins=False):
        jax.debug.callback(lambda idx: seen_indices.append(int(idx)), steps)
        return stub_checks(previous, row, p, constants, steps, margins=margins)

    def masked_scan_reference(start, history, count, first_step, parameters, constants):
        failed, maxima, ratios = stub_checks(
            start, start, parameters, constants, first_step, margins=True
        )
        first = jnp.where(failed, 0, -1).astype(jnp.int64)

        def advance(carry, inputs):
            previous, cur_first, cur_maxima, cur_ratios = carry
            row, index = inputs
            f, vals, rate = stub_checks(
                previous, row, parameters, constants, first_step + index, margins=True
            )
            live = index <= count
            cur_first = jnp.where(live & (cur_first < 0) & f, index, cur_first)
            cur_maxima = jnp.where(live, jnp.maximum(cur_maxima, vals), cur_maxima)
            cur_ratios = jnp.where(live, jnp.maximum(cur_ratios, rate), cur_ratios)
            return (row, cur_first, cur_maxima, cur_ratios), None

        indices = jnp.arange(1, WIDTH + 1, dtype=jnp.int64)
        (_, first, maxima, ratios), _ = jax.lax.scan(
            advance, (start, first, maxima, ratios), (history, indices)
        )
        return first, maxima, ratios

    ref_fn = jax.jit(masked_scan_reference)
    params = Parameters(jnp.asarray(0.1))
    for count in (0, 1, 5, WIDTH):
        start, history = window(count, marked=(2,) if count >= 2 else ())
        seen_indices.clear()
        got = tuple(
            np.asarray(v)
            for v in row_checks._compiled_window_checks(
                start, history, np.int64(count), np.int64(FIRST_STEP), params, None,
                checks=recording_checks,
            )
        )
        jax.effects_barrier()
        assert seen_indices == [FIRST_STEP + k for k in range(count + 1)]
        expected = tuple(
            np.asarray(v)
            for v in ref_fn(start, history, np.int64(count), np.int64(FIRST_STEP), params, None)
        )
        for a, b in zip(got, expected, strict=True):
            assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.mark.parametrize(
    ("plants", "expected"),
    [
        (dict(start_bad=1.0), [0, -1, -1]),  # Row 0, the window's start, is checked.
        (dict(marked=(5,)), [5, -1, -1]),  # The last real row is checked.
        (dict(marked=(2, 4)), [2, -1, -1]),  # Each check's first failing row.
        (dict(broken=(3,)), [-1, 3, -1]),  # Row 3's predecessor is row 2: the chain breaks.
    ],
)
def test_the_first_failing_row_of_each_check(plants, expected):
    assert summary(5, **plants).first.tolist() == expected


@pytest.mark.parametrize(
    ("first", "ratio", "decided", "reason"),
    [
        ([-1, -1, -1], row_checks.HOST_DECIDES_ABOVE, "device", None),  # At the band: device.
        ([-1, -1, -1], np.nextafter(row_checks.HOST_DECIDES_ABOVE, 1.0), "host", "above_band"),
        ([-1, -1, -1], np.nan, "host", "above_band"),  # NaN is not within the band.
        ([-1, -1, -1], np.inf, "host", "above_band"),
        ([-1, 2, -1], 0.0, "host", "failed"),  # A failure decides before the margins.
    ],
)
def test_the_device_decides_only_clean_windows_within_the_band(first, ratio, decided, reason):
    s = row_checks.Summary(np.array(first), np.zeros(2), np.array([ratio]))
    outcome = row_checks.decide(s, CHECKS, ("chain",))
    assert (outcome.decided_by, outcome.handed_back) == (decided, reason)
    assert outcome.failing == ({"chain": 2} if reason == "failed" else {})


# ------------------------------------------------------------------ admission and refusals


def definition(**execution):
    raw = surface_pump_fixtures.definition("release", solver=imex.ARS222_ID)
    raw["experiment"]["end_time"] = 0.0012
    raw["experiment"]["observation_times"] = [0.0, 0.0012]
    raw["execution"].update(execution)
    return raw


def test_the_policy_records_row_checks_only_in_device_mode():
    assert WindowPolicy(5, "checkpoints").to_dict() == {
        "window_steps": 5,
        "recording": "checkpoints",
    }
    device = WindowPolicy(5, "checkpoints", "device")
    assert device.to_dict() == {
        "window_steps": 5,
        "recording": "checkpoints",
        "row_checks": "device",
    }
    assert WindowPolicy(**device.to_dict()) == device
    for value in ("Device", "", None, True):
        with pytest.raises(ConfigError, match="row_checks must be host or device"):
            WindowPolicy(5, "checkpoints", value)


def test_device_mode_refuses_what_it_cannot_serve(monkeypatch):
    policy = WindowPolicy(3, "checkpoints", "device")
    plan_windows(parse_spec(definition()), policy)  # Admitted.
    with pytest.raises(ConfigError, match="requires a compiled run"):
        plan_windows(parse_spec(definition(jit=False)), policy)
    spec = parse_spec(definition())
    batch = BatchSpec((WorldSpec(1, spec),), 1, 2**53 - 1, 2**53 - 1)
    for planner in (plan_batch_windows, plan_vector_windows):
        with pytest.raises(ConfigError, match="scalar windowed path only"):
            planner(batch, policy)
    with monkeypatch.context() as patch:
        patch.setattr(surface_pump, "device_checks", lambda *a: None)
        with pytest.raises(ConfigError, match="device checks that report margins"):
            plan_windows(spec, policy)
    with monkeypatch.context() as patch:
        patch.delattr(surface_pump, "DEVICE_DIAGNOSTICS")
        with pytest.raises(ConfigError, match="missing DEVICE_DIAGNOSTICS"):
            plan_windows(spec, policy)
    with monkeypatch.context() as patch:  # Two diagnostic lists that drift apart fail closed.
        patch.setattr(surface_pump, "DEVICE_DIAGNOSTICS", surface_pump.DEVICE_DIAGNOSTICS[:-1])
        with pytest.raises(ConfigError, match="differ in max_global_charge_bound_ratio"):
            next(iter(iter_windows(spec, policy)))


def test_device_mode_is_refused_on_a_gpu_backend(monkeypatch):
    """GPU device mode requires XLA_FLAGS to unambiguously set --xla_gpu_deterministic_ops=true
    and a qualified model/field solver; refused fail-closed otherwise before touching CUDA."""
    spec = parse_spec(definition(backend="gpu"))
    batch_gpu = BatchSpec((WorldSpec(1, spec),), 1, 2**53 - 1, 2**53 - 1)
    policy = WindowPolicy(3, "checkpoints", "device")
    bad_flags = (
        "",
        "--xla_gpu_deterministic_ops=true_extra",
        '--xla_gpu_deterministic_ops="',
        "--xla_gpu_deterministic_ops=true --xla_gpu_deterministic_ops=false",
        "--xla_gpu_deterministic_ops=false --xla_gpu_deterministic_ops=true",
        "--xla_gpu_deterministic_ops=true --xla_gpu_deterministic_ops=0",
        "--xla_gpu_deterministic_ops=true --xla_gpu_deterministic_ops=FALSE",
        "--xla_gpu_deterministic_ops=true --noxla_gpu_deterministic_ops",
        "--xla_gpu_deterministic_ops=true --xla_gpu_deterministic_ops",
    )
    for flags in bad_flags:
        monkeypatch.setenv("XLA_FLAGS", flags)
        with pytest.raises(ConfigError, match="--xla_gpu_deterministic_ops=true"):
            plan_windows(spec, policy)
        with pytest.raises(ConfigError, match="--xla_gpu_deterministic_ops=true"):
            plan_vector_windows(batch_gpu, WindowPolicy(3, "checkpoints"))
    plan_windows(spec, WindowPolicy(3, "checkpoints"))  # Host mode admits it.
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")
    plan_windows(spec, policy)  # Admitted with exact deterministic-ops flag on qualified model.
    unqualified = definition(backend="gpu")
    unqualified["execution"]["field_solver"] = (
        "cells.solver.capacitive_reduction_gauged_damped_newton@3"
    )
    unqualified_spec = parse_spec(unqualified)
    with pytest.raises(ConfigError, match="not qualified for field_solver"):
        plan_windows(unqualified_spec, policy)
    with pytest.raises(ConfigError, match="not qualified for.*field_solver"):
        plan_vector_windows(
            BatchSpec((WorldSpec(1, unqualified_spec),), 1, 2**53 - 1, 2**53 - 1),
            WindowPolicy(3, "checkpoints"),
        )


SPARSE = "cells.solver.sparse_capacitive_reduction_gauged_damped_newton@1"


def test_vector_windows_refuse_the_composite_on_a_gpu(monkeypatch):
    """GPU vector windows require XLA_FLAGS=--xla_gpu_deterministic_ops=true on qualified pump and
    composite models (dense @2 and FR-17 sparse @1), failing closed without the flag or on any
    unqualified model/solver before any device is touched; on CPU they plan regardless of
    XLA_FLAGS."""
    from validation.continuity.dev_run import cohort as replacement_cohort
    from validation.gap_junction_tissue import neither
    from validation.tissue import pump_water_fixtures as wfx

    dt = neither.step(1e-13, 2)
    raw = neither.coupled_world(1e-13, neither.STAGE1_END_UNITS, end=4 * dt, shape="line")
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    # Without the deterministic-ops flag, GPU planning is refused for both @1 and composite.
    pump_gpu = parse_spec(definition(backend="gpu"))
    with pytest.raises(ConfigError, match="--xla_gpu_deterministic_ops=true"):
        plan_vector_windows(
            BatchSpec((WorldSpec(1, pump_gpu),), 1, 2**53 - 1, 2**53 - 1),
            WindowPolicy(3, "checkpoints"),
        )
    for solver in ("cells.solver.capacitive_reduction_gauged_damped_newton@2", SPARSE):
        for backend in ("gpu", "cpu"):
            raw["execution"].update(field_solver=solver, backend=backend)
            batch = BatchSpec((WorldSpec(1, parse_spec(raw)),), 1, 2**53 - 1, 2**53 - 1)
            if backend == "cpu":
                plan_vector_windows(batch, WindowPolicy(3, "checkpoints"))
                continue
            with pytest.raises(ConfigError, match="--xla_gpu_deterministic_ops=true"):
                plan_vector_windows(batch, WindowPolicy(3, "checkpoints"))
    # Unqualified DEVICE_CHECKS models (water@1, water@2, replacement@1) fail closed on GPU both
    # without and with XLA_FLAGS.
    water1 = wfx.with_water(wfx.heredity_cell("D", end_time=0.01))
    water1["execution"]["backend"] = "gpu"
    water2 = wfx.with_symport(water1, flux_mmol_L_h=15.0, steepness=0.12)
    unqualified_batches = (
        BatchSpec((WorldSpec(1, parse_spec(water1)),), 1, 2**53 - 1, 2**53 - 1),
        BatchSpec((WorldSpec(1, parse_spec(water2)),), 1, 2**53 - 1, 2**53 - 1),
        replacement_cohort(40, backend="gpu"),
    )
    for flags in (None, "--xla_gpu_deterministic_ops=true"):
        if flags is None:
            monkeypatch.delenv("XLA_FLAGS", raising=False)
        else:
            monkeypatch.setenv("XLA_FLAGS", flags)
        for bad_batch in unqualified_batches:
            with pytest.raises(ConfigError, match="not qualified on a GPU"):
                plan_vector_windows(bad_batch, WindowPolicy(3, "checkpoints"))
    # With the exact flag, qualified GPU dense @2 and sparse @1 composite cohorts plan cleanly.
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")
    for solver in ("cells.solver.capacitive_reduction_gauged_damped_newton@2", SPARSE):
        raw["execution"].update(field_solver=solver, backend="gpu")
        batch = BatchSpec((WorldSpec(1, parse_spec(raw)),), 1, 2**53 - 1, 2**53 - 1)
        plan_vector_windows(batch, WindowPolicy(3, "checkpoints"))


def test_device_mode_is_refused_for_a_live_retiring_composition(monkeypatch):
    """Not yet qualified: a dividing world's partition retires cells, so its device checks read
    adjusted rows, whose refusals have no planted test yet; vector windows also refuse live
    retiring compositions on GPU."""
    from validation.division import division_crossrev as division

    raw = division.division_worlds()["division_compact"]
    spec = parse_spec(raw)
    with pytest.raises(ConfigError, match="live retiring operator"):
        plan_windows(spec, WindowPolicy(3, "checkpoints", "device"))
    plan_windows(spec, WindowPolicy(3, "checkpoints"))  # Host mode admits it.
    cpu_batch = BatchSpec((WorldSpec(1, spec),), 1, 2**53 - 1, 2**53 - 1)
    plan_vector_windows(cpu_batch, WindowPolicy(3, "checkpoints"))  # CPU vector windows admit it.
    raw_gpu = dict(raw, execution=dict(raw["execution"], backend="gpu"))
    gpu_batch = BatchSpec((WorldSpec(1, parse_spec(raw_gpu)),), 1, 2**53 - 1, 2**53 - 1)
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")
    with pytest.raises(ConfigError, match="live retiring operator"):
        plan_vector_windows(gpu_batch, WindowPolicy(3, "checkpoints"))


def test_the_cli_passes_row_checks_to_admission(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps(definition(jit=False)))
    refused = cli("windowed", "validate", config, "--row-checks", "device")
    assert refused.returncode == 2 and "requires a compiled run" in refused.stderr
    assert cli("windowed", "validate", config).returncode == 0
