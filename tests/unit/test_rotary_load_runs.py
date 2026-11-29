"""FR-61 and FR-62's runs: the rotor axis compiled (docs/ROTARY_LOAD_DESIGN.md §14.7), tier 2.

- **World A:** two free rotors on a population axis of length zero, one torque switching and one
  rotor locked at breakpoints, in one compile. The run is the closed form (ω = τ/γ on each step),
  the device's row checks are the host's, and a restart from the checkpoint at a breakpoint ends
  bit for bit where the whole run ends.
- **World B:** a composite world with a compartment's pool (cells.operator.cell_owned_compartments@1,
  the one operator the composite admits beside a rotor), a K+ leak on the owner's wall, and a
  turned rotor with drag under torque and lock schedules, its population moving K into the pool and
  keeping its one-way records. Every ledger closes on the host's checks and the device's, the
  records close to the booked cycles, refusal 4 admits the population's moves at the pool's node by
  its law's two step terms, and a restart at a breakpoint ends bit for bit.
- **The restart across two processes,** under X2 (the rotary-load protocol's B3 and its TABLE.md
  §3's registered path): world B's checkpoint at a breakpoint, X2's record with it, is written to a
  snapshot and loaded in a second process, which runs to the end and writes its final checkpoint:
  bit for bit the whole run's, X2's record included. It rests on programs compiled again giving the
  same bits (one machine, one thread, one build).

Its reason: the first rotor axis, and the first built-in kind's own ledgers, run compiled.
"""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cells.definitions.energy_check_spec import CHECK_ID
from cells.definitions.specs import parse_spec
from cells.execution.ledger_pairs import end_pairs
from cells.execution.runner import run
from cells.execution.state import initialise
from cells.kinds import transporter
from cells.records.io import load_snapshot, write_snapshot
from cells.registry.models import get_model
from tests.unit import test_cycle_kind as tc
from tests.window_row_check_fixtures import windows
from validation.tissue import compartment_fixtures as cfx
from validation.tissue import secreted_species_fixtures as fx

ROOT = Path(__file__).resolve().parents[2]
DT, END = 1e-3, 0.016
BREAK = 0.008  # A breakpoint of both worlds' schedules: a step boundary and an observed row.
OUTPUTS = [k * 0.004 for k in range(5)]


def world_a():
    """Two free rotors (no population): r0's torque switches at 8 ms, r1 is locked from 12 ms."""
    rotors = [tc.shaft("r0", None, (1.5, "rad_per_s"), 2), tc.shaft("r1", None, (0.5, "Hz"))]
    controls = [
        tc.torque("r0", (0.0, 3.0), (BREAK, -1.5)),
        dict(tc.torque("r1", (0.0, 2.0)), lock=[{"time": 0.0, "locked": 0}, {"time": 0.012, "locked": 1}]),
    ]  # fmt: skip
    raw = tc.rotor_world([], rotors, controls, end=END)
    raw["experiment"]["observation_times"] = OUTPUTS
    return raw


def world_b():
    """The compartment's pool beside a turned rotor (the module docstring): K moves from the owner
    (end a of contact_0, the law's P) into ecs_0 (N); its torque switches at 8 ms and it is locked
    from 10 to 13 ms."""
    raw = fx.face_free(dt=DT, end=END, observation_times=OUTPUTS)
    raw = cfx._live(cfx.with_compartments(raw, [cfx.compartment()]))
    population = tc.rotary("m0", ion="K", host=cfx.PATCH, c=3, lam=0.5, zeta=0.5, k=1e-8)
    rotor = tc.shaft("r0", "m0", (0.02, "Hz"), 1, host=cfx.PATCH)
    raw["model"][transporter.MODEL_KEY] = {"populations": [population], "rotors": [rotor]}
    lock = [{"time": 0.0, "locked": 0}, {"time": 0.010, "locked": 1}, {"time": 0.013, "locked": 0}]
    raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
        dict(tc.torque("r0", (0.0, -0.5), (BREAK, -1.5)), lock=lock)
    ]
    return raw


def world_c():
    """World B's cell and pool on @3 alone, without the compartments' declaration: the form a
    registered run takes, and the smaller program for X2's two compiles."""
    raw = world_b()
    m = raw["model"]
    m["id"] = m.pop("inner_model")
    m.pop("operators")
    return raw


def with_x2(raw):
    out = copy.deepcopy(raw)
    out["execution"]["energy_check"] = {"check": CHECK_ID, "integration_error_cap": 2e-3}
    return out


def same_state(a, b):
    return all(
        np.asarray(x).dtype == np.asarray(y).dtype and np.asarray(x).tobytes() == np.asarray(y).tobytes()
        for x, y in zip(a, b, strict=True)
    )


def device_run(spec, checkpoint=None):
    """(the windows of width 4 with the device's row checks, {time: row}, the end-of-run result):
    one compiled window program for a whole run and for a restart from any 4-step boundary."""
    out = windows(spec, 4, "device", checkpoint)
    assert any(w.row_checks.decided_by == "device" for w in out)
    rows = {}
    for w in out:
        for k, t in enumerate(np.asarray(w.times)):
            rows[float(t)] = type(w.final.state)(*(np.asarray(v)[k] for v in w.history))
    return out, rows, SimpleNamespace(spec=spec, final=out[-1].final)


def host_checks(spec, rows):
    """The host's checks of every row (check_values), from t = 0: its diagnostics."""
    model = get_model(spec.model)
    times = sorted(rows)
    history = model.STATE_TYPE(*(np.stack(v) for v in zip(*(rows[t] for t in times), strict=True)))
    steps = np.array([int(round(t / DT)) for t in times])
    return model.check_values(history, spec, steps=steps)


def test_free_rotors_run_their_closed_form_compiled_check_on_the_device_and_restart_bitwise():
    """World A: the compiled windows' angles and drag heats are the closed form's sums (ω = τ/γ on
    each step); every row passes the device's checks and the host's; the restart at the breakpoint
    ends bit for bit; the end-of-run pairs hold both rotor ledgers. One window program and the row
    checks': about 30 s."""
    spec = parse_spec(world_a())  # The built-in registries, as a registered run's.
    whole, rows, result = device_run(spec)
    gamma = np.array([1.5, 0.5 / (2 * np.pi)])
    tau = np.array([[3.0, 2.0]] * 8 + [[-1.5, 2.0]] * 8)
    held = np.array([[1.0, 1.0]] * 12 + [[1.0, 0.0]] * 4)
    omega = tau / gamma * held
    assert omega.shape[0] == int(round(END / DT)) and sorted(rows)[0] == 0.0
    assert len(rows) == omega.shape[0] + 1  # Every accepted row, t = 0 first.
    f = result.final.state
    turned = np.sum(np.abs(omega) * DT, axis=0)
    assert np.all(np.abs(f.rotor_angle_rad - np.sum(omega * DT, axis=0)) <= 8e-16 * turned)
    drag = np.sum(np.array([2, 1]) * gamma * omega**2 * DT * 1e-9, axis=0)
    assert np.allclose(f.rotor_dissipated_energy_pJ, drag, rtol=4e-15, atol=0)
    diagnostics = host_checks(spec, rows)
    assert diagnostics["max_rotor_turns_error_rad"] == 0.0
    assert diagnostics["max_rotor_energy_error_pJ"] <= 1e-23
    for w in whole:
        assert w.diagnostics["max_rotor_energy_error_pJ"] <= 1e-23
    pairs = end_pairs(result)
    assert {"rotor_energy", "rotor_turns"} <= set(pairs)
    assert all(abs(r) <= t for r, t in pairs.values())
    at_break = next(w.final for w in whole if w.final.time == BREAK)
    restarted, _, end = device_run(spec, at_break)
    assert same_state(f, end.final.state)


def test_a_turned_rotor_beside_a_compartments_pool_closes_every_ledger_and_restarts_bitwise():
    """World B: every row passes the device's checks and the host's, the one-way records close to
    the booked cycles, the lock holds the rotor's angle bit for bit, the pool takes the moved K,
    and the restart at the breakpoint ends bit for bit. One window program and the row checks':
    about 35 s."""
    spec = parse_spec(world_b())  # The built-in registries, as a registered run's.
    whole, rows, result = device_run(spec)
    f = result.final.state
    first = rows[0.0]
    assert same_state(first, initialise(spec).state)
    diagnostics = host_checks(spec, rows)
    assert diagnostics["max_rotor_energy_error_pJ"] <= 1e-20
    assert diagnostics["max_rotor_turns_error_rad"] <= 1e-10
    assert all(abs(r) <= t for r, t in end_pairs(result).values())
    forward, backward = float(f.cycle_forward_fmol[0, 0]), float(f.cycle_backward_fmol[0, 0])
    cycles = float(f.cycle_count[0, 0])
    assert forward > 0 and backward > 0 and cycles > 0
    assert abs(forward - backward - cycles) <= 1e-12 * (forward + backward)
    # Locked from 10 to 13 ms: the 12 ms row's angle is the 10 ms row's, bit for bit, and the
    # angle grows again after 13 ms.
    angle = {t: np.asarray(rows[t].rotor_angle_rad) for t in (0.010, 0.012, END)}
    assert float(angle[0.010][0]) > 0.0 and angle[0.010].tobytes() == angle[0.012].tobytes()
    assert float(angle[END][0]) > float(angle[0.012][0])
    ids = list(spec.model.species_ids)
    node = [o.id for o in spec.model.extracellular].index(cfx.NODE)
    k = ids.index("K")
    moved = float(f.extracellular_amount_increment[k, node] - first.extracellular_amount_increment[k, node])
    assert moved == pytest.approx(cycles, rel=1e-9)  # One K into the pool per cycle.
    at_break = next(w.final for w in whole if w.final.time == BREAK)
    restarted, _, end = device_run(spec, at_break)
    assert same_state(f, end.final.state)


SECOND_PROCESS = """
import sys
from pathlib import Path

from cells.execution.runner import run
from cells.records.io import load_snapshot, write_snapshot

root = Path(sys.argv[1])
saved = load_snapshot(root / "breakpoint")
result = run(saved.spec, saved.checkpoint)
write_snapshot(root / "final", result.spec, result.final)
print("done")
"""


def test_the_restart_across_two_processes_continues_bit_for_bit_with_its_x2_record(tmp_path):
    """World C (world B's turned rotor and pool on @3 alone) under X2, the protocol's B3: the
    registered path, the checkpoint at the breakpoint, X2's record with it, written to a snapshot
    and loaded in a second process that compiles its programs again, ends bit for bit where the
    whole run ends, X2's record included. (In one process a restart is world B's row above, and X2's
    record across one is its own tests'.) The end-of-run pairs give X2's pair for the energy
    ledger. One X2 compile in each process, both in the built-in registries, as the registered
    path's: about 380 s, nearly all of it the two compiles."""
    spec = parse_spec(with_x2(world_c()))
    whole = run(spec)
    checkpoint = whole.checkpoint_at(BREAK)
    pairs = end_pairs(whole)
    assert abs(pairs["energy"][0]) <= pairs["energy"][1]
    write_snapshot(tmp_path / "breakpoint", spec, checkpoint)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]),
        JAX_ENABLE_X64="1",
        JAX_PLATFORMS="cpu",
    )
    done = subprocess.run(
        [sys.executable, "-B", "-c", SECOND_PROCESS, str(tmp_path)],
        env=env, capture_output=True, text=True, timeout=1200, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-4000:]
    saved = load_snapshot(tmp_path / "final")
    assert saved.checkpoint.step_index == whole.final.step_index
    assert same_state(whole.final.state, saved.checkpoint.state)
    assert whole.final.energy_check.same(saved.checkpoint.energy_check)
    json.dumps(saved.checkpoint.energy_check.to_dict())  # A finite record, as stored.
