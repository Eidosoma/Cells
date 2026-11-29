"""FR-59's landing 1 under X2, compiled (tier 3): a reversing pump's trapezoid on the compiled
path, and the runner handing a booked world's history to X2 (the lead's rulings of 29 November
2026; the design note's §16.6).

The world is invented (validation/empty_pool_transport/worlds.py; the build's development runs 6, 7
and 10):
- a pump of 10 fmol/s, and K and Cl leaks of 1e-10 m/s that fill the pool past the pump's stall;
- 31 steps of 50 ms under X2 at 2e-3, in one scalar window with the host's checks.

The claims:
- **The trapezoid on the compiled path.** The pump books its trapezoid at steps 28 to 30. The
  recorded excess grows there and nowhere else, and on every row the energy ledger equals it to
  rounding.
- **The runner hands the history to X2.** X2 holds the three steps: they are held out of band and
  never counted, and the run passes. With the hold patched out (energy_check.excess_mask returning
  None), the same run is refused at accepted step 29, its corrected residual four times its
  allowance (development run 7's case). The second run reuses the first run's compiled program.

**Why tier 3:** X2's doubled window program on this world compiles slowly. It took 3 min 16 s under
load (development run 10), more than tier 2's cap allows.

**Its seconds:** 455 s in its call, 482 s wall, on CPU 6 beside other jobs, with the machine's load
average about 70 on 32 CPUs. The lead's cold measurement replaces this figure.
"""

import numpy as np
import pytest

from cells.definitions.specs import parse_spec
from cells.execution import energy_check as energy
from cells.execution.errors import NumericalError
from cells.registry.models import get_model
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
    eps = np.finfo(float).eps
    for row, recorded in zip(rows[1:], excess[1:], strict=True):
        flows = sum(
            float(np.abs(np.asarray(getattr(row, k))).sum())
            for k in row._fields
            if k.endswith(("_dissipated_energy_pJ", "_work_pJ"))
        )
        assert abs(float(model.balances(row, p)["energy"]) - recorded) <= 64 * eps * flows
    monkeypatch.setattr(energy, "excess_mask", lambda history: None)  # The hold patched out.
    refused = "a sixteenth of the integration error at accepted step 29"
    with pytest.raises(NumericalError, match=refused):
        windows(spec, STEPS, "host")
