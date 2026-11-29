"""FR-59's landing 1 compiled: the exact charged booking through the scalar windows (tier 2).

cells.heat.exact_free_energy_heat@1 on @3's patches, channel populations and Na/K pumps (D430;
docs/EMPTY_POOL_TRANSPORT_DESIGN.md §15 and §16). The world is invented
(validation/empty_pool_transport/worlds.py):
- a cell, a finite pool at a potassium trace of 1e-15 mM, and a held bath at +20 mV;
- the Na/K pump, a Cl route, and K and Na leak populations;
- 16 steps of 20 ms, in windows of 4.

The claims:
- **Host and device windows.** Device windows restarted from the host run's checkpoint at the 8th
  step give the host run's later windows bit for bit: every array and the observations. Their
  diagnostics agree (tests/window_row_check_fixtures.py).
- **The ledger.** The energy ledger closes to rounding on every row, which today's booking refuses
  at its first row (test_heat_bookings_formula.py). The recorded excess stays 0.

X2 beside the booking is not run here. It holds a step whose recorded excess grows (the lead's
ruling (a)), and its rows are in test_step_doubled_energy_windows.py. Its doubled window program
compiled in 329 s under load on this world, too slow for this tier.

**Why a new file:** it is the only compiled path through the exact charged booking and its recorded
excess (the build plan's §6). test_heat_bookings_probe.py, at 67 s, cannot take it under the 90 s
cap.

**Its seconds:** 42.9 s on CPU 6 beside other jobs, with the machine's load average about 29 on 32
CPUs. That covers one compile of the window program and the device checks' compile. The lead's cold
measurement replaces this figure.
"""

import numpy as np

from cells.definitions.specs import parse_spec
from cells.registry.models import get_model
from tests.window_row_check_fixtures import assert_agreement, assert_same_windows, windows
from validation.empty_pool_transport import worlds as pool_worlds

STEPS, DT, WIDTH, CUT = 16, 2e-2, 4, 8


def world():
    raw = pool_worlds.cell_pool(
        1e-15, dt=DT, steps=STEPS, bath=True, phi_b=0.02, bookings=pool_worlds.EXACT_PICKS,
        observe_every=5,
    )  # Observed at steps 0, 5, 10, 15 and 16: none at the cut, which a restart does not observe.
    return raw


def test_the_exact_charged_booking_runs_compiled_and_restarts_on_the_device_bitwise():
    spec = parse_spec(world())
    model = get_model(spec.model)
    host = windows(spec, WIDTH, "host")
    cut = next(w.final for w in host if w.final.step_index == CUT)
    device = windows(spec, WIDTH, "device", cut)
    later = host[CUT // WIDTH :]
    assert_same_windows(later, device)
    assert assert_agreement(spec, later, device) == len(device)
    eps = np.finfo(float).eps
    rows = [
        type(w.final.state)(*(np.asarray(v)[k] for v in w.history))
        for w in host
        for k in range(len(w.times))
    ]
    assert len({float(t) for w in host for t in w.times}) == STEPS + 1
    p = model.initial_values(spec)[1]
    for row in rows[1:]:  # The ledger to rounding at every row, in the compiled rollout too.
        flows = sum(
            float(np.abs(np.asarray(getattr(row, k))).sum())
            for k in row._fields
            if k.endswith(("_dissipated_energy_pJ", "_work_pJ"))
        )
        assert flows > 0 and abs(float(model.balances(row, p)["energy"])) <= 64 * eps * flows
    final = host[-1].final
    assert not np.any(np.asarray(final.state.exact_heat_excess_pJ))
    assert "exact_heat_excess_pJ" in vars(host[-1].observations)
