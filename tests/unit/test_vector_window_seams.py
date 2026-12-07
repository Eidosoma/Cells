"""The vector path's seams for packed planners (docs/WINDOW_DEVICE_CHECKS_DESIGN.md §5).

- window_arguments gives a cohort's first window as the program receives it: abstractly (no
  device placement) with the same compile key as the real launch, whose executable a probe
  compiled from the abstract arguments serves.
- Every refusal of one world carries its WorldRefusal as exc.refusal; the exception's class and
  message are unchanged (admission and start here; step, check and observation refusals in
  test_vector_window_world_mode.py).
- max_working_bytes refusals are MemoryRefusal, a ConfigError with the same messages.
- Carried refusals (refusals="world") are checked before planning.
"""

from dataclasses import replace

import jax
import pytest

from cells.definitions.specs import ConfigError
from cells.execution import vector_windows
from cells.execution.batch import (
    BatchSpec,
    MemoryRefusal,
    WorldRefusal,
    checkpoint_batch_limits,
    plan_batch,
)
from cells.execution.errors import NumericalError
from cells.execution.resources import trace_bytes
from cells.execution.vector_windows import (
    compile_window,
    iter_vector_windows,
    plan_vector_windows,
    run_vector_windowed,
    window_arguments,
    window_key,
)
from tests.unit.test_vector_windows import POLICY, cohort, definition


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


def test_window_arguments_share_the_launch_key_and_executable():
    spec = cohort([definition(), definition(scale=1.1)])
    plan = plan_vector_windows(spec, POLICY)
    abstract = window_arguments(plan, abstract=True)
    real = window_arguments(plan)
    assert all(isinstance(v, jax.ShapeDtypeStruct) for v in jax.tree.leaves(abstract.args))
    assert all(isinstance(v, jax.Array) for v in jax.tree.leaves(real.args))
    assert abstract.rows == real.rows == plan.observation_rows
    assert set(abstract.starts) == {1, 2}
    key = window_key(abstract.model, abstract.args, abstract.rows)
    assert key == window_key(real.model, real.args, real.rows)
    vector_windows._EXECUTABLES.clear()
    _, seconds, _ = compile_window(abstract.model, abstract.args, abstract.rows)
    assert seconds > 0
    result = run_vector_windowed(spec, POLICY)  # The probe's executable serves the run.
    assert result.timings["compile_seconds"] == 0.0


def test_carried_refusals_are_checked():
    spec = cohort([definition(), definition(scale=1.1)])
    record = WorldRefusal(2, "check", "WorldCheckError", "World 2: planted")
    with pytest.raises(ConfigError, match="require"):
        iter_vector_windows(spec, POLICY, refused={2: record})
    with pytest.raises(ConfigError, match="WorldRefusal"):
        iter_vector_windows(spec, POLICY, refusals="world", refused={3: record})
    with pytest.raises(ConfigError, match="batch or world"):
        run_vector_windowed(spec, POLICY, refusals="worlds")


def test_admission_and_start_refusals_carry_their_world(monkeypatch):
    spec = cohort([definition(), definition(scale=1.1)])
    starts = dict(next(iter_vector_windows(spec, POLICY)).checkpoints)
    starts[2] = replace(starts[2], step_index=starts[2].step_index + 1)
    with pytest.raises(ConfigError) as caught:
        plan_vector_windows(spec, POLICY, starts)
    record = caught.value.refusal
    assert (record.world_id, record.stage, record.error) == (2, "admission", "ConfigError")
    assert record.message == str(caught.value) and record.message.startswith("World 2: ")
    plan = plan_vector_windows(spec, POLICY)

    def refuse(*args, **kwargs):
        raise NumericalError("planted start refusal")

    monkeypatch.setattr(vector_windows, "validate_checkpoint", refuse)
    with pytest.raises(NumericalError) as caught:
        window_arguments(plan)
    record = caught.value.refusal
    assert (record.world_id, record.stage, record.error) == (1, "start", "NumericalError")
    assert str(caught.value) == record.message == "World 1: planted start refusal"


def test_memory_refusals_are_typed_with_unchanged_messages(monkeypatch):
    spec = cohort([definition(), definition(scale=1.1)])
    small = replace(spec, max_working_bytes=1)
    with pytest.raises(MemoryRefusal, match="^Checkpoint aggregate arrays exceed batch") as caught:
        plan_vector_windows(small, POLICY)
    assert isinstance(caught.value, ConfigError) and caught.value.stage == "checkpoints"
    assert caught.value.required_bytes > caught.value.limit_bytes == 1
    assert not hasattr(caught.value, "refusal")  # The batch's size, never a world's refusal.
    storage = 2 * sum(trace_bytes(w.simulation, 0, 0) for w in spec.worlds)
    estimate = plan_vector_windows(spec, POLICY).estimated_working_bytes
    assert storage < estimate
    with pytest.raises(MemoryRefusal, match="^Estimated vectorized rows exceed batch") as caught:
        plan_vector_windows(replace(spec, max_working_bytes=storage), POLICY)
    assert caught.value.stage == "estimate" and caught.value.required_bytes == estimate

    real = vector_windows.compile_window

    def inflated(model, args, rows):
        compiled, seconds, memory = real(model, args, rows)
        sizes = {"argument_size_in_bytes": 0, "output_size_in_bytes": 0, **(memory or {})}
        return compiled, seconds, sizes | {"temp_size_in_bytes": 2**52}

    monkeypatch.setattr(vector_windows, "compile_window", inflated)
    with pytest.raises(MemoryRefusal, match="^Compiled vectorized window needs") as caught:
        run_vector_windowed(spec, POLICY)
    assert caught.value.stage == "compiled" and caught.value.required_bytes > 2**52
    # The guarded batch path's max_working_bytes refusals are MemoryRefusal too.
    guarded = BatchSpec(spec.worlds, 2, 10**6, 1)
    with pytest.raises(MemoryRefusal, match="^Checkpoint aggregate arrays exceed batch"):
        checkpoint_batch_limits(guarded)
    with pytest.raises(MemoryRefusal, match="^Estimated aggregate arrays exceed batch"):
        plan_batch(guarded)


def test_shared_leaf_in_axes_none_seams_and_parity(monkeypatch):
    """SharedLeaf shares large cohort-identical resident leaves via in_axes=None without
    changing keys/seams, false-sharing varying or differing-bit leaves, or moving results."""
    import numpy as np

    from cells.definitions.specs import parse_spec
    from cells.execution.state import initialise
    from cells.execution.vector_windows import (
        SharedLeaf,
        _bytes_equal,
        _is_shared,
        spec_world_key,
    )
    from cells.numerics import surface_imex as imex
    from validation.tissue import surface_pump_fixtures

    # Guardrails: no nested SharedLeaf; exact byte equality distinguishes -0.0 and NaN bits.
    with pytest.raises(TypeError, match="cannot wrap another SharedLeaf"):
        SharedLeaf(SharedLeaf(np.zeros(2)))
    assert not _bytes_equal(np.array([-0.0]), np.array([0.0]))
    assert not _bytes_equal(np.array([1.0], dtype=np.float32), np.array([1.0], dtype=np.float64))
    assert _bytes_equal(np.array([np.nan]), np.array([np.nan]))

    # Baseline run with sharing disabled (reusing any cached unshared executable) vs lowered
    # threshold (64 B) exercising SharedLeaf on a real compiled @1 cohort.
    specs = [definition(), definition(scale=1.1)]
    spec = cohort(specs)
    monkeypatch.setattr(vector_windows, "SHARED_LEAF_MIN_BYTES", 10**12)
    baseline = run_vector_windowed(spec, POLICY)

    monkeypatch.setattr(vector_windows, "SHARED_LEAF_MIN_BYTES", 64)
    vector_windows._EXECUTABLES.clear()
    # W=1 never wraps leaves in SharedLeaf.
    single_plan = plan_vector_windows(cohort([specs[0]]), POLICY)
    single_real = window_arguments(single_plan)
    assert not any(_is_shared(v) for v in jax.tree.leaves(single_real.args, is_leaf=_is_shared))

    # W=2 heterogeneous worlds share identical large leaves while keeping state/rounds/varying
    # leaves batched; abstract and real window_arguments match keys and reuse one executable.
    plan = plan_vector_windows(spec, POLICY)
    abstract = window_arguments(plan, abstract=True)
    real = window_arguments(plan)
    assert all(isinstance(v, jax.ShapeDtypeStruct) for v in jax.tree.leaves(abstract.args))
    assert all(isinstance(v, jax.Array) for v in jax.tree.leaves(real.args))
    assert not any(
        _is_shared(v) for v in jax.tree.leaves(real.args[:7], is_leaf=_is_shared)
    )  # state + rounds never shared
    shared_param_names = {
        name
        for name, val in zip(real.args[7]._fields, real.args[7], strict=True)
        if _is_shared(val)
    }
    assert "field_capacitor_matrix" in shared_param_names
    assert not _is_shared(real.args[7].pump_capacity)  # Varies across the two worlds.
    key = window_key(abstract.model, abstract.args, abstract.rows)
    assert key == window_key(real.model, real.args, real.rows)
    assert key[0] == spec_world_key(abstract.model, specs[0], initialise(specs[0]))

    # Reject SharedLeaf placed illegally in state or round arguments.
    bad_args = (SharedLeaf(real.args[0]), *real.args[1:])
    with pytest.raises(ValueError, match="cannot use SharedLeaf"):
        window_key(real.model, bad_args, real.rows)

    _, compiled_s, _ = compile_window(abstract.model, abstract.args, abstract.rows)
    assert compiled_s > 0.0
    shared_run = run_vector_windowed(spec, POLICY)
    assert shared_run.timings["compile_seconds"] == 0.0

    # States and diagnostics agree tightly (bitwise on small @1) with unshared baseline.
    for wid in (1, 2):
        for a, b in zip(
            shared_run.worlds[wid].final.state, baseline.worlds[wid].final.state, strict=True
        ):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        assert shared_run.worlds[wid].diagnostics == baseline.worlds[wid].diagnostics

    # Varying capacitance in world 2 changes field_capacitor_matrix: must NOT be shared, and
    # must produce a distinct window_key from the shared-topology cohort.
    raw_cap = surface_pump_fixtures.definition("release", solver=imex.ARS222_ID)
    raw_cap["experiment"]["end_time"] = 0.0012
    raw_cap["experiment"]["observation_times"] = [0.0, 0.0007, 0.0012]
    for m in raw_cap["model"]["membranes"]:
        m["capacitance_F"] *= 1.25
    varied_spec = cohort([specs[0], parse_spec(raw_cap)])
    varied_plan = plan_vector_windows(varied_spec, POLICY)
    varied_abs = window_arguments(varied_plan, abstract=True)
    varied_real = window_arguments(varied_plan)
    assert not _is_shared(varied_abs.args[7].field_capacitor_matrix)
    assert not _is_shared(varied_real.args[7].field_capacitor_matrix)
    varied_key = window_key(varied_abs.model, varied_abs.args, varied_abs.rows)
    assert varied_key == window_key(varied_real.model, varied_real.args, varied_real.rows)
    assert varied_key != key

    # Replica cohort with explicit differing checkpoint layouts in the same plan.groups:
    # _abstract_resident and resident_inputs must inspect each world's layout (not just group[0]).
    replica_spec = cohort([specs[0], specs[0]])
    replica_plan = plan_vector_windows(replica_spec, POLICY)
    assert replica_plan.groups == ((0, 1),)
    cp1 = initialise(specs[0])
    cp2 = initialise(parse_spec(raw_cap))
    # Build two distinct Checkpoint objects whose layouts differ on field_capacitor_matrix;
    # bypass start validation via _abstract_resident / resident_inputs directly to test grouping.
    diff_starts = {1: cp1, 2: replace(cp1, layout=cp2.layout)}
    sharding = jax.sharding.SingleDeviceSharding(jax.devices("cpu")[0])
    _, abs_p, _, _ = vector_windows._abstract_resident(
        replica_plan, diff_starts, varied_real.model, sharding
    )
    _, real_p, _, _, _ = vector_windows.resident_inputs(
        replica_plan, diff_starts, varied_real.model, jax.devices("cpu")[0]
    )
    assert not _is_shared(abs_p.field_capacitor_matrix)
    assert not _is_shared(real_p.field_capacitor_matrix)
    assert abs_p.field_capacitor_matrix.shape == real_p.field_capacitor_matrix.shape
    assert jax.tree.structure(abs_p) == jax.tree.structure(real_p)

    # Synthetic fast check of step-refusal & check-failure propagation with SharedLeaf params:
    # avoids a second 30 s full-model compile while verifying _vector_window masking/bits.
    import jax.numpy as jnp

    def toy_step(state, dt, control, p, active):
        nxt = state + dt * (p["shared"] @ state + p["scale"] * control)
        return nxt, jnp.all(nxt < 10.0)

    def toy_checks(prev, row, p, c, step_idx):
        bad = jnp.any(row > c["limit"])
        return jnp.array([bad]), jnp.array([jnp.max(jnp.abs(row))])

    state0 = jnp.array([[0.5, 0.5], [0.5, 0.5]])
    steps = jnp.full((2, 3), 0.5)
    counts = jnp.array([3, 3], dtype=jnp.int32)
    table = jnp.array([[0.1, 0.1], [2.0, 2.0]])
    index = jnp.zeros((2, 3), dtype=jnp.int32)
    slots = jnp.full((2, 3), 1, dtype=jnp.int32)
    origin = jnp.zeros((2,), dtype=jnp.int64)
    mat = jnp.array([[0.5, 0.0], [0.0, 0.5]])
    params_sh = {"shared": SharedLeaf(mat), "scale": jnp.array([1.0, 4.0])}
    params_st = {"shared": jnp.stack([mat, mat]), "scale": jnp.array([1.0, 4.0])}
    active_sh = SharedLeaf(jnp.array([True, True]))
    active_st = jnp.array([[True, True], [True, True]])
    const_sh = {"limit": SharedLeaf(jnp.array(3.0))}
    const_st = {"limit": jnp.array([3.0, 3.0])}
    o_sh = vector_windows._compiled_vector_window(
        state0,
        steps,
        counts,
        table,
        index,
        slots,
        origin,
        params_sh,
        active_sh,
        const_sh,
        step=toy_step,
        checks=toy_checks,
        rows=1,
    )
    o_st = vector_windows._compiled_vector_window(
        state0,
        steps,
        counts,
        table,
        index,
        slots,
        origin,
        params_st,
        active_st,
        const_st,
        step=toy_step,
        checks=toy_checks,
        rows=1,
    )
    assert np.array_equal(np.asarray(o_sh[1]), np.array([-1, 1], dtype=np.int32))
    for a, b in zip(o_sh, o_st, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
