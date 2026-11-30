"""FR-59's landing 1 under X2, compiled (tier 3): a reversing pump's trapezoid on the compiled
path, and the runner handing a booked world's history to X2 (the lead's rulings of 29 November
2026; the design note's §16.6).

The world is invented (validation/empty_pool_transport/worlds.py; the build's development runs 6, 7
and 10):
- a pump of 10 fmol/s, and K and Cl leaks of 1e-10 m/s that fill the pool past the pump's stall;
- 31 steps of 50 ms under X2 at 2e-3, in one scalar window with the host's checks.

The claims:
- **The trapezoid on the compiled path.** The pump books its trapezoid at steps 28 to 30. The
  recorded excess changes there and nowhere else, and on every row the energy ledger less the
  excess lies within its rounding bound B_K.
- **The runner hands the history to X2.** X2 holds the three steps: they are held out of band and
  never counted, and the run passes. With the hold patched out (energy_check.excess_mask returning
  None), the same run is refused at accepted step 29, its corrected residual four times its
  allowance (development run 7's case). The second run reuses the first run's compiled program.
- **A dropped level is refused at its cut row.** The checkpoint at step 29 with its recorded excess
  dropped is refused by validate_checkpoint: its row check now holds the identity, which refuses it
  at accepted step 29. Before the identity's check it passed (the lead's ruling of 29 November
  2026).
- **The state is the default's, compiled** (claim 3). A held-bath world at a positive start (5 mM),
  where today's booking passes, run by the default and by the exact booking through the scalar
  windows: every state field the two share is equal at every step, bit for bit, except the heat
  fields the booking writes.

**Why tier 3:** X2's doubled window program on this world compiles slowly. It took 3 min 16 s under
load (development run 10), more than tier 2's cap allows.

**Its seconds:** 139 s in its two calls (84.5 s for X2's run with the restart, 54.7 s for the
default against the exact booking), on CPU 6 beside other jobs. An earlier, more loaded run took
455 s for X2's alone. The lead's cold measurement replaces these figures.
"""

import dataclasses

import numpy as np
import pytest

from cells.definitions.specs import parse_spec
from cells.execution import energy_check as energy
from cells.execution.errors import NumericalError
from cells.registry.models import get_model
from tests.unit.test_heat_bookings_formula import _identity as identity
from tests.window_row_check_fixtures import windows
from validation.empty_pool_transport import worlds

STEPS, DT = 31, 0.05


def world():
    raw = worlds.cell_pool(
        1e-15, dt=DT, steps=STEPS, leak=dict(K=1e-10, Cl=1e-10), capacity=10.0,
        bookings=worlds.EXACT_PICKS, observe_every=STEPS,
    )  # fmt: skip
    raw["execution"]["energy_check"] = dict(
        check="cells.execution.step_doubled_energy@1", integration_error_cap=2e-3
    )
    return raw


def test_x2_holds_the_compiled_trapezoid_steps_and_refuses_them_without_the_hold(monkeypatch):
    spec = parse_spec(world())
    model = get_model(spec.model)
    run = windows(spec, STEPS, "host")
    record = run[-1].final.energy_check
    assert record.held_out_of_band == 3 and record.counted_q.size == 0
    rows = [
        type(w.final.state)(*(np.asarray(v)[k] for v in w.history))
        for w in run
        for k in range(len(w.times))
    ]
    assert len(rows) == STEPS + 1
    excess = np.array([float(np.sum(np.asarray(row.exact_heat_excess_pJ))) for row in rows])
    assert np.flatnonzero(np.diff(excess) != 0).tolist() == [28, 29, 30]  # The compiled trapezoid.
    p = model.initial_values(spec)[1]
    for k, row in enumerate(rows[1:], 1):  # The ledger less the excess within B_K, every row.
        residual, bound = identity(model, spec, p, row, k)
        assert residual <= bound
    cut = run[0].checkpoint_at(29 * DT)  # A restart whose recorded level is dropped at the cut.
    zero = np.zeros_like(cut.state.exact_heat_excess_pJ)
    dropped = dataclasses.replace(cut, state=cut.state._replace(exact_heat_excess_pJ=zero))
    with pytest.raises(NumericalError, match="accounting failed: exact_energy") as stopped:
        windows(spec, STEPS, "host", dropped)
    assert "accepted step 29" in str(stopped.value)
    monkeypatch.setattr(energy, "excess_mask", lambda history: None)  # The hold patched out.
    refused = "a sixteenth of the integration error at accepted step 29"
    with pytest.raises(NumericalError, match=refused):
        windows(spec, STEPS, "host")


def test_the_compiled_state_is_the_defaults_under_the_booking():
    """Claim 3, compiled: the default and the exact booking, one held-bath world at 5 mM, every
    shared state field equal at every step bit for bit but the heat fields the booking writes."""
    raw = worlds.cell_pool(5.0, bath=True, phi_b=0.02, steps=8)
    plain = windows(parse_spec(raw), 8, "host")
    exact = windows(parse_spec(dict(raw, model=dict(raw["model"], heat_bookings=dict(
        worlds.EXACT_PICKS)))), 8, "host")  # fmt: skip
    booked = {"membrane_dissipated_energy_pJ", "channel_dissipated_energy_pJ",
              "pump_dissipated_energy_pJ"}  # fmt: skip
    a, b = plain[-1], exact[-1]
    assert a.times.tobytes() == b.times.tobytes()
    for name in a.history._fields:
        if name not in booked:
            x, y = np.asarray(getattr(a.history, name)), np.asarray(getattr(b.history, name))
            assert x.dtype == y.dtype and x.tobytes() == y.tobytes(), name
    for name in booked:  # The booking does write them.
        assert np.asarray(getattr(a.history, name)).tobytes() != np.asarray(
            getattr(b.history, name)
        ).tobytes()

