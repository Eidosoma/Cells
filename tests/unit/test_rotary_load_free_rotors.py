"""FR-61's free rotors compiled (docs/ROTARY_LOAD_DESIGN.md §14.7, §15), tier 2.

**World A:** two free rotors on a population axis of length zero, one torque switching and one rotor
locked at breakpoints, in one compile (tests/unit/test_rotary_load_runs.py's world_a). The run is the
closed form (ω = τ/γ on each step), every row passes the device's checks and the host's, a restart
from the checkpoint at a breakpoint ends bit for bit where the whole run ends, and the end-of-run
pairs hold both rotor ledgers.

Its reason: the first rotor axis run compiled, a free rotor's on its own. Its seconds: 23 to 37 on a
quieter CPU, up to 68 beside other jobs (one window program and the device's row checks' compile).
"""

import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution.ledger_pairs import end_pairs
from tests.unit.test_rotary_load_runs import BREAK, DT, END, device_run, host_checks, same_state, world_a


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
