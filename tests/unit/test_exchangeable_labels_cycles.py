"""FR-58's option (b) compiled (docs/EXCHANGEABLE_LABEL_DESIGN.md §16 and §18): host_p_world's three
bodies as groups that state complete cycles (validation/labels/cycle_fixtures.py), carried by K4
inside the compiled inner step over 64 steps of 1 ms.

Seconds and reason (D224): 54.68 s measured quietly and cold on one core at 7a40c308 (tier 2), one
compile and 64 steps. It is the only compiled run of option (b)'s path: the kinds' cycles
report, the owner's map and K4 inside the jitted step. Registered laws only (the lead's ruling 3
(b)); it runs in host_p_world because the one-end laws need its closure. Its twin, every physical
field bit for bit with the label owner removed, is tier 3's
tests/unit/test_exchangeable_labels_cycles_twin.py (the lead's ruling (C')), since the two compiles
together pass 60 s.

- Every step holds; the closure diagnostic stays at rounding and every row's shares a partition.
- Each body's tracer moves as the run's own one-way cycles (FR-50's records) say. NAD's and QH2's
  tracer copies at the cell are c1's forward cycles, and oxidised cytochrome c's at the lumen four
  times c4's, within rel 1e-5. Under the step rule since D453 they agree to about 1e-10 (the
  rule's plan, §3.5). The about 1e-7 seen before was the closure's gap booked on c1's backward
  record, not a backward flux (D453's correction to D447).
- Each body's tracer total over its sites is the start's, within K4's stated bound summed over the
  steps: no body crosses to the bath.
- The readout (cells.assays.group_amounts) gives the same copies.
"""

import math

import numpy as np
import pytest

from cells.assays.group_amounts import group_amounts
from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from cells.operators import species_labels as sl
from validation.labels import cycle_fixtures as cf

EPS = math.ulp(1.0)
STEPS = 64
BODIES = {"nad": ("NADH", "NAD"), "q": ("Q", "QH2"), "cytc": ("cytc_red", "cytc_ox")}


@pytest.fixture(scope="module")
def bodies():
    spec = parse_spec(cf.bodies_world(steps=STEPS))
    return spec, run(spec)


def _copies(spec, obs, group, carrier, node, row):
    """A group row's tracer copies at a node and saved row (its copies are 1 a molecule)."""
    (owner,) = [d for o, d, _ in cs.entries(spec) if o.LABEL_OWNER]
    rows = [r.id for r in sl.labelled_rows(owner)]
    ids = list(spec.model.species_ids)
    cells = [c.id for c in spec.model.cells]
    j, s = rows.index(f"{group}/{carrier}"), ids.index(carrier)
    if node in cells:
        k = cells.index(node)
        return np.asarray(obs.amount)[row, s, k] * np.asarray(obs.label_share)[row, j, 1, k]
    k = [c.id for c in spec.model.extracellular].index(node)
    return (np.asarray(obs.extracellular_amount)[row, s, k]
            * np.asarray(obs.label_outside_share)[row, j, 1, k])  # fmt: skip


def test_option_b_holds_every_step_with_its_closure_and_partition(bodies):
    """The run completes, so every step held; the closure stays at rounding, and the shares stay in
    [0, 1] and sum to 1 within SHARE_ULPS at every saved row."""
    _, result = bodies
    obs = result.observations
    assert np.asarray(obs.label_closure_relative).max() <= 64 * EPS
    for name in ("label_share", "label_outside_share"):
        shares = np.asarray(getattr(obs, name))
        assert np.all(shares >= 0) and np.all(shares <= 1)
        assert np.abs(shares.sum(axis=2) - 1).max() <= 128 * EPS


def test_each_bodys_tracer_follows_its_cycles_and_keeps_its_total(bodies):
    """Module docstring: first order against FR-50's one-way records, and each total within K4's
    bound summed over the steps; the readout agrees."""
    spec, result = bodies
    obs = result.observations
    (decl,) = [d for k, d in spec.model.kinds if k == "cells.kind.transporter@1"]
    pops = [t.id for t in decl]
    forward = np.asarray(obs.cycle_forward_fmol)[-1]  # [mode, population]
    c1, c4 = forward[0, pops.index("c1")], forward[0, pops.index("c4")]
    assert _copies(spec, obs, "nad", "NAD", "cell_0", -1) == pytest.approx(c1, rel=1e-5)
    assert _copies(spec, obs, "q", "QH2", "cell_0", -1) == pytest.approx(c1, rel=1e-5)
    assert _copies(spec, obs, "cytc", "cytc_ox", "lumen_0", -1) == pytest.approx(4 * c4, rel=1e-5)
    nodes = [c.id for c in spec.model.cells] + [c.id for c in spec.model.extracellular]
    for group, carriers in BODIES.items():
        total = [
            sum(_copies(spec, obs, group, c, node, row) for c in carriers for node in nodes)
            for row in (0, -1)
        ]
        pool = sum(
            np.asarray(obs.amount)[0, list(spec.model.species_ids).index(c)].sum()
            + np.asarray(obs.extracellular_amount)[0, list(spec.model.species_ids).index(c)].sum()
            for c in carriers
        )
        bound = STEPS * (2 * 12 + 16) * EPS * 2 * pool  # §16.2's, with I + O at most the pools.
        assert abs(total[1] - total[0]) <= bound, (group, total, bound)
    readout = group_amounts(
        spec,
        dict(
            observation_times=np.asarray(spec.experiment.observation_times),
            observed_amount=np.asarray(obs.amount),
            observed_extracellular_amount=np.asarray(obs.extracellular_amount),
            observed_label_share=np.asarray(obs.label_share),
            observed_label_outside_share=np.asarray(obs.label_outside_share),
        ),
    )
    nad = readout["groups"]["nad"]["carriers"]["NAD"]["cells"]["cell_0"]["tracer"][-1]
    assert nad == _copies(spec, obs, "nad", "NAD", "cell_0", -1)
