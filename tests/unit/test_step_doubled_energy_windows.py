"""FR-18's X2, the step-doubled energy check, through the scalar windows (execution.energy_check,
D224; docs/FR18_CRITERION_X_2026-11-18.md, its implementation section).

The world is FR-18's refused arm, Figure 5a at g = 100 and dt/16 (dt x rate 0.63), for 12 steps.
Today's check refuses it at its first row. Every step is counted, and |R| is near 1e-2 pJ, far
above the floor. Windows are 5 steps, a partial last window included.
- Host and device parity, and the restart: the device windows continue from the host run's first
  window's checkpoint, written and loaded. They give the host run's later windows bit for bit:
  every array, the energy record and X2's diagnostics (tests/window_row_check_fixtures.py).
- A record at any row: a checkpoint taken mid-window (RunResult.checkpoint_at) carries the record
  that a run split there carries, so a restart from it continues the record bit for bit. The
  windowed writer's snapshots carry their records too.
- The record binds its state. A planted heat x (1 + 1e-6), FR-3's registered plant's form, is
  refused. So are a record without the check and the check without a record. Without the check, a
  checkpoint writes today's files.

About 40 s: one compile of the doubled window program, which every later run here reuses, and the
device checks' compile. It is a new file (D224 allows one for a new feature) because its row would
take test_window_row_checks_families.py past the 90 s measuring cap.
"""

import dataclasses
import json
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.runner import validate_checkpoint
from cells.execution.state import initialise
from cells.execution.windows import WindowPolicy
from cells.records.io import load_snapshot, write_snapshot
from cells.records.window_io import write_windowed_run
from tests.window_row_check_fixtures import assert_agreement, assert_same_windows, windows

WIDTH = 5
STEPS = 12


@pytest.fixture(scope="module", autouse=True)
def x64():
    jax.config.update("jax_enable_x64", True)


def step_doubled_world(steps=STEPS):
    from validation.gap_junction_tissue import worlds

    network = worlds.figure5_network(100.0)
    dt = worlds.BASE_DT_S / 16.0
    raw = worlds.linear_network(network.cells, network.edges, network.probes, dt=dt)
    raw["experiment"]["end_time"] = steps * dt
    raw["experiment"]["observation_times"] = [0.0, 7 * dt, steps * dt]
    raw["execution"]["energy_check"] = dict(
        check="cells.execution.step_doubled_energy@1", integration_error_cap=3e-2
    )
    return raw


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    spec = parse_spec(step_doubled_world())
    host = windows(spec, WIDTH, "host")
    first = write_snapshot(tmp_path_factory.mktemp("x2") / "first", spec, host[0].final)
    device = windows(spec, WIDTH, "device", load_snapshot(first).checkpoint)
    return SimpleNamespace(spec=spec, host=host, device=device, first=first)


def same_state(a, b):
    return all(
        np.asarray(x).tobytes() == np.asarray(y).tobytes()
        for x, y in zip(a.state, b.state, strict=True)
    )


def test_device_windows_restarted_from_a_snapshot_are_the_host_run_bit_for_bit(runs):
    host, device = runs.host[1:], runs.device
    assert [len(w.times) - 1 for w in runs.host] == [5, 5, 2]
    assert_same_windows(host, device)
    assert assert_agreement(runs.spec, host, device) == len(device)
    record = runs.host[-1].final.energy_check
    assert record.counted_q.size == STEPS  # Every step counted.
    assert 4.0 < float(np.median(record.counted_q)) < 4.6


def test_a_checkpoint_mid_window_carries_the_record_a_split_run_carries(runs, tmp_path):
    spec, window = runs.spec, runs.host[0]
    assert window.checkpoint_at(window.final.time).energy_check.same(window.final.energy_check)
    mid = window.checkpoint_at(float(window.times[3]))
    assert mid.step_index == 3 and mid.energy_check.counted_q.size == 3
    rest = windows(spec, WIDTH, "host", mid)
    assert rest[-1].final.energy_check.same(runs.host[-1].final.energy_check)
    assert same_state(rest[-1].final, runs.host[-1].final)
    write_windowed_run(
        tmp_path / "run", spec, WindowPolicy(WIDTH, "checkpoints"), checkpoint_times=[mid.time]
    )
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert manifest["resources"]["energy_check"]["counted_steps"] == STEPS
    snapshot = load_snapshot(tmp_path / "run" / "snapshots" / "step-0000000003").checkpoint
    assert snapshot.energy_check.same(mid.energy_check)


def test_a_step_doubled_checkpoint_binds_its_record_and_writes_it_only_with_the_check(
    runs, tmp_path
):
    """The written checkpoint's record loads bit for bit, and binds its state. A planted heat x
    (1 + 1e-6) is refused by the binding, the only energy guard on a loaded checkpoint (an edited
    row's jump would enter the next step's d and d'' alike and be held)."""
    spec = runs.spec
    loaded = load_snapshot(runs.first).checkpoint
    assert loaded.energy_check.same(runs.host[0].final.energy_check)
    heat = np.asarray(loaded.state.junction_dissipated_energy_pJ) * (1 + 1e-6)
    planted = dataclasses.replace(
        loaded, state=loaded.state._replace(junction_dissipated_energy_pJ=heat)
    )
    with pytest.raises(ConfigError, match="does not hold its state's residual"):
        validate_checkpoint(spec, planted, energy_check=True)
    data = spec.to_dict()
    del data["execution"]["energy_check"]
    off = parse_spec(data)
    with pytest.raises(ConfigError, match="needs a definition that selects it"):
        validate_checkpoint(off, loaded)
    with pytest.raises(ConfigError, match="carries its energy record"):
        validate_checkpoint(spec, dataclasses.replace(loaded, energy_check=None), energy_check=True)
    written = write_snapshot(tmp_path / "off", off, initialise(off))
    assert sorted(p.name for p in written.iterdir()) == ["manifest.json", "state.npz"]
    assert "energy_check" not in json.loads((written / "manifest.json").read_text())


def test_the_doubled_step_is_keyed_on_what_its_closures_read(runs):
    """D305's fix, both ways, on the host (no compile): a definition that differs only in its end
    time, observations and max_steps reuses the doubled step, and with it the compiled rollout, so
    a run to another length no longer recompiles X2's rollout; other material floors, or another
    solver, get their own step."""
    from cells.execution import energy_check as energy
    from cells.numerics.surface_imex import IMPLICIT_CONDUCTANCES_ID
    from cells.registry.models import get_model

    def step(data):
        spec = parse_spec(data)
        model = get_model(spec.model)
        return energy.doubled_step(model, spec, model.initial_values(spec)[1])

    first = step(runs.spec.to_dict())
    longer = step_doubled_world(STEPS + 3)
    longer["execution"]["max_steps"] += 7
    assert step(longer) is first
    floors = step_doubled_world()
    floors["execution"]["material_balance_atol_fmol"] = dict.fromkeys(
        floors["execution"]["material_balance_atol_fmol"], 5e-11
    )
    solver = step_doubled_world()
    solver["execution"]["solver"] = IMPLICIT_CONDUCTANCES_ID
    assert step(floors) is not first
    assert step(solver) is not first


M1_ENERGY = (  # The rotary-load protocol's M1 form of the energy ledger's clause (its TABLE.md §5).
    r"(?<![A-Za-z0-9_])energy ledger: residual (?P<r>[+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?) pJ, "
    r"tolerance (?P<t>[+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?) pJ"
)


def test_a_stop_ends_in_the_energy_clause_after_todays_message():
    """FR-61 and FR-62's owed item (the rotary-load protocol's B12): X2's per-row stop and its
    whole-run conditions each keep today's message as the head, then the clause `energy ledger:
    residual <|C|> pJ, tolerance <allowance> pJ` and the accepted step (cells.execution.errors).
    Planted on the host's decision, no compile: a held step far above today's bound at its row,
    and a median step ratio outside the band. Under 0.1 s."""
    import re

    from cells.execution import energy_check as energy
    from cells.execution.errors import NumericalError, message_head

    spec = SimpleNamespace(energy_check=SimpleNamespace(integration_error_cap=2e-3))
    record = energy.initial_record(0.0)
    values = (np.array([5.0]), np.array([1.0]), np.array([1e-12]), np.array([1.0]), np.array([1.0]))
    with pytest.raises(NumericalError) as raised:
        energy.check_segment(spec, record, 0, values, np.array([False]), rtol=0.0)
    message = str(raised.value)
    assert message_head(message).startswith(energy.MESSAGE + "a held step's change exceeds")
    clause = re.search(M1_ENERGY, message)
    assert clause and message.endswith("accepted step 1"), message
    allowance = energy.floor(1.0, 1.0)  # The held step adds no |a|: the floor alone.
    assert float(clause["r"]) == 0.0 and float(clause["t"]) == allowance
    counted = energy.EnergyCheckRecord(0.5, 0.0, 0.0, 0.0, np.array([9.0, 9.0, 9.0]), 0)
    with pytest.raises(NumericalError) as raised:
        energy.decide(counted, pair=lambda: (-2e-9, 1e-12), step=40)
    message = str(raised.value)
    assert message_head(message).startswith(energy.MESSAGE + "the order condition")
    clause = re.search(M1_ENERGY, message)
    assert (float(clause["r"]), float(clause["t"])) == (2e-9, 1e-12), message
    assert message.endswith("accepted step 40")
    assert energy.decide(energy.initial_record(0.0)) == energy.summary(energy.initial_record(0.0))


def test_a_step_whose_recorded_excess_changes_is_held_and_counts_toward_the_held_cap():
    """FR-59's exact charged booking beside X2 (the lead's ruling (a), 29 November 2026), on the
    host's decision.
    - **The world.** The invented reversal world (validation/empty_pool_transport/worlds.py; the
      build's development runs 6 and 7). Its steps 28 to 30 book the pump's trapezoid, so its
      recorded excess changes there.
    - **The values.** Steps 26 to 30 are taken whole and as two halves by @3's host step, with X2's
      own terms (energy_check.terms) at the rows.
    - **The rows:**
      - the hold admits the honest steps, never counts them, and counts them toward the cap;
      - with the hold patched out, the step at accepted step 29 is refused, its corrected residual
        four times its allowance: development run 7's case;
      - with six steps already held, the three more exceed the cap of 8, and the run is refused
        at its end;
      - the mirror case: a half changes the excess while the full step books exactly. With the
        doubled step's sixth value it is held and never counted; with that value patched out it is
        refused at accepted step 27; and it counts toward the cap.
    One small compile of X2's row terms: 5.7 to 10.3 s on CPU 6 beside other jobs, the lead's cold
    measurement to replace."""
    from cells.execution import energy_check as energy
    from cells.execution.errors import NumericalError
    from cells.execution.schedule import control_values
    from cells.registry.models import get_model
    from validation.empty_pool_transport import worlds

    dt, first = 0.05, 26
    raw = worlds.cell_pool(
        1e-15, dt=dt, steps=40, leak=dict(K=1e-10, Cl=1e-10), capacity=10.0,
        bookings=worlds.EXACT_PICKS,
    )  # fmt: skip
    raw["execution"]["energy_check"] = dict(
        check="cells.execution.step_doubled_energy@1", integration_error_cap=2e-3
    )
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    c = control_values(spec, [0.0])
    control = type(c)(*(np.asarray(v)[0] for v in c))

    def step(s, h):
        s, ok = model.imex_step(s, h, control, p, xp=np)
        return s, bool(ok)

    for _ in range(first):
        state, ok = step(state, dt)
        assert ok
    row_terms, residual = (jax.jit(f) for f in energy.terms(model, spec, p))
    rows, values = [state], []
    for _ in range(5):  # As X2's doubled step: the halves' validity is recorded, not required.
        full, ok = step(state, dt)
        assert ok
        half, first_ok = step(state, 0.5 * dt)
        half, second_ok = step(half, 0.5 * dt)
        r, f, m = (float(v) for v in row_terms(full, p))
        values.append((r, float(residual(half, p)), f, m, first_ok and second_ok))
        rows.append(full)
        state = full
    columns = zip(*rows, strict=True)
    history = type(rows[0])(*(np.stack([np.asarray(v) for v in vs]) for vs in columns))
    excess = energy.excess_mask(history)
    assert excess.tolist() == [False, False, True, True, True]  # Steps 28, 29 and 30.
    values = tuple(np.asarray(v) for v in zip(*values, strict=True))
    record, events = energy.initial_record(float(residual(rows[0], p))), np.zeros(5, dtype=bool)
    held, _ = energy.check_segment(spec, record, first, values, events, rtol=2e-3, excess=excess)
    assert held.held_out_of_band == 3 and held.counted_q.size == 0
    assert energy.decide(held)["held_cap"] == 8
    patched = "a sixteenth of the integration error at accepted step 29"  # The hold patched out:
    with pytest.raises(NumericalError, match=patched):
        energy.check_segment(spec, record, first, values, events, rtol=2e-3)
    crowded = dataclasses.replace(record, held_out_of_band=6)
    over, _ = energy.check_segment(spec, crowded, first, values, events, rtol=2e-3, excess=excess)
    with pytest.raises(NumericalError, match="9 out-of-band steps are held, above the cap of 8"):
        energy.decide(over)
    # The mirror case (the lead's ruling of 29 November): at accepted step 27 the full step books
    # exactly while a half changes the excess, planted as the halves' residual moving by 300 eps M
    # (inside the count threshold, 1000 eps M), with the doubled step's sixth value marking it.
    r, rh, f, m, ok = (np.array(v, copy=True) for v in values)
    rh[0] += 300 * energy.EPS * m[0]
    flags = np.zeros(5, dtype=bool)
    flags[0] = True
    mirrored = (r, rh, f, m, ok, flags)
    held, _ = energy.check_segment(spec, record, first, mirrored, events, rtol=2e-3, excess=excess)
    assert held.held_out_of_band == 4 and held.counted_q.size == 0  # Held, never counted.
    unflagged = (r, rh, f, m, ok)  # The halves' flag patched out.
    with pytest.raises(NumericalError, match="integration error at accepted step 27"):
        energy.check_segment(spec, record, first, unflagged, events, rtol=2e-3, excess=excess)
    crowded = dataclasses.replace(record, held_out_of_band=5)  # 5 + 3 + the mirror's 1 = 9.
    over, _ = energy.check_segment(spec, crowded, first, mirrored, events, rtol=2e-3, excess=excess)
    with pytest.raises(NumericalError, match="9 out-of-band steps are held, above the cap of 8"):
        energy.decide(over)


def test_turned_rotor_solve_share_floor_admits_pumping_world_and_still_catches_misbooking():
    """D459: a turned rotor's root-solve mismatch RT w (J_solved - J_net) is constant-rate, so
    step-doubling does not subtract it; rotor_solve_floor adds the rotor_energy ledger's
    SOLVE_SHARE floor to X2 on turned-rotor worlds only (static None on non-rotor and free-rotor
    worlds). Verifies the D459 pumping world P h=0.0625 (pass with floor, match end_pair, catch
    1e-11 * F planted misbooking, refuse negative/NaN floor, None on non-rotor & free-rotor)."""
    from cells.execution import energy_check as energy
    from cells.execution.errors import NumericalError
    from cells.execution.schedule import control_values
    from cells.registry.models import get_model
    from validation.rotary_load import worlds as rl_worlds

    # 1. Static absence (D148): non-rotor world and free-rotor world return None.
    non_rotor_spec = parse_spec(step_doubled_world())
    non_rotor_ckpt = initialise(non_rotor_spec)
    assert energy.rotor_solve_floor_at(non_rotor_ckpt.state, non_rotor_ckpt.layout) is None
    non_rotor_hist = type(non_rotor_ckpt.state)(
        *(np.stack([np.asarray(v), np.asarray(v)]) for v in non_rotor_ckpt.state)
    )
    assert energy.rotor_solve_floor(non_rotor_hist, non_rotor_ckpt.layout) is None

    free_block = dict(
        end_s=0.25,
        outputs_s=[0.0, 0.0625, 0.125, 0.1875, 0.25],
        temperature_K=300.15,
        ion=None,
        membrane=None,
        population=None,
        rotor=dict(count=1, turned=False, drag=dict(value=0.0171, per="rad_per_s")),
        torque_pN_nm=[[0.0, -21.73]],
        lock=[[0.0, 0]],
        execution=dict(material_tolerance_fmol=1e-11),
    )
    free_spec = parse_spec(
        rl_worlds.definition(free_block, 0.0625, energy_check=dict(cap=2e-3))
    )
    free_ckpt = initialise(free_spec)
    assert energy.rotor_solve_floor_at(free_ckpt.state, free_ckpt.layout) is None
    free_hist = type(free_ckpt.state)(
        *(np.stack([np.asarray(v), np.asarray(v)]) for v in free_ckpt.state)
    )
    assert energy.rotor_solve_floor(free_hist, free_ckpt.layout) is None

    # 2. D459 pumping world P at h = 0.0625 s (4 steps on host, exact row_terms).
    dt, steps = 0.0625, 4
    p_block = dict(
        end_s=dt * steps,
        outputs_s=[dt * i for i in range(steps + 1)],
        temperature_K=300.15,
        ion=dict(held=True, start_mM=dict(P=78.16, N=0.47), valence=0, volumes_pL=None),
        membrane=None,
        population=dict(
            capacity_fmol_s=8.9e-9, steps_per_turn=4, load_share=0.5, voltage_share=0.5, slip=None
        ),
        rotor=dict(count=1, turned=True, drag=dict(value=0.0171, per="rad_per_s")),
        torque_pN_nm=[[0.0, -21.73]],
        lock=[[0.0, 0]],
        execution=dict(material_tolerance_fmol=1e-11),
    )
    spec = parse_spec(rl_worlds.definition(p_block, dt, energy_check=dict(cap=2e-3)))
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    c = control_values(spec, [0.0])
    control = type(c)(*(np.asarray(v)[0] for v in c))
    row_terms, residual = (jax.jit(f) for f in energy.terms(model, spec, p))

    rows, values = [state], []
    for _ in range(steps):
        full, ok = model.imex_step(state, dt, control, p, xp=np)
        assert bool(ok)
        half, ok1 = model.imex_step(state, 0.5 * dt, control, p, xp=np)
        half, ok2 = model.imex_step(half, 0.5 * dt, control, p, xp=np)
        r_val, f_val, m_val = (float(v) for v in row_terms(full, p))
        values.append((r_val, float(residual(half, p)), f_val, m_val, bool(ok1) and bool(ok2)))
        rows.append(full)
        state = full

    history = type(rows[0])(*(np.stack([np.asarray(v) for v in col]) for col in zip(*rows, strict=True)))
    values = tuple(np.asarray(v) for v in zip(*values, strict=True))
    extra_floor = energy.rotor_solve_floor(history, p)
    assert extra_floor is not None and extra_floor.shape == (steps,)
    assert np.all(extra_floor > 0.0)
    assert extra_floor[-1] == energy.rotor_solve_floor_at(rows[-1], p)

    record = energy.initial_record(float(residual(rows[0], p)))
    events = np.zeros(steps, dtype=bool)
    after, diag = energy.check_segment(
        spec, record, 0, values, events, rtol=2e-3, extra_floor=extra_floor
    )
    assert diag["max_step_doubled_energy_ratio"] < 0.25
    assert energy.decide(after)["largest_ratio"] == diag["max_step_doubled_energy_ratio"]

    # end_pair matches check_segment's allowance and passes |C| <= allowance.
    final_ckpt = dataclasses.replace(
        initialise(spec), time=dt * steps, step_index=steps, state=rows[-1], energy_check=after
    )
    end_c, end_tol = energy.end_pair(model, spec, final_ckpt)
    expected_tol = energy.floor(float(steps), float(values[3][-1])) + float(extra_floor[-1]) + (
        energy.KAPPA * after.sum_abs_a
    )
    assert abs(end_c) <= end_tol
    assert np.isclose(end_tol, expected_tol, rtol=1e-14, atol=0.0)

    # Plant A: constant-rate 1e-12 * F misbooking (even below the solve-share floor, above 1000
    # eps M) gives q = 1 on every step, so decide() refuses on the order condition.
    r_oob, rh_oob, f_arr, m_arr, ok_arr = (np.array(v, copy=True) for v in values)
    plant_a = 1e-12 * f_arr[0]
    r_oob += plant_a * np.arange(1, steps + 1, dtype=np.float64)
    rh_oob += plant_a * np.arange(1, steps + 1, dtype=np.float64)
    oob_after, _ = energy.check_segment(
        spec, record, 0, (r_oob, rh_oob, f_arr, m_arr, ok_arr), events, rtol=2e-3,
        extra_floor=extra_floor,
    )
    assert oob_after.held_out_of_band == steps
    with pytest.raises(NumericalError, match="the order condition: the median step ratio 1"):
        energy.decide(oob_after)

    # Plant B: a 1e-10 * F residual jump above the solve-share floor (with halves' dh inside
    # rounding) is caught immediately at accepted step 1 by |C| > allowance.
    r_bad = np.array(values[0], copy=True)
    r_bad += 1e-10 * f_arr[0]
    with pytest.raises(NumericalError, match="a sixteenth of the integration error at accepted step 1"):
        energy.check_segment(
            spec, record, 0, (r_bad, values[1], f_arr, m_arr, ok_arr), events, rtol=2e-3,
            extra_floor=extra_floor,
        )

    # Non-finite or negative extra_floor is refused (never silently widens).
    for bad in (np.full(steps, np.nan), np.full(steps, -1e-22)):
        with pytest.raises(NumericalError, match="non-finite residual, flow or magnitude"):
            energy.check_segment(
                spec, record, 0, values, events, rtol=2e-3, extra_floor=bad
            )
