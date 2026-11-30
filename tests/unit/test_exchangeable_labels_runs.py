"""FR-58's compiled world (docs/EXCHANGEABLE_LABEL_DESIGN.md §10): groups carried by K1 through a
compiled composite run, beside the unlabelled twin.

Seconds and reasons (D224): 52.81 s measured quiet and cold on one core at 63906cf8 (tier 2), in two
compiles, timed apart at about 0.64 and 0.36 of it:
- the labelled run, the only compiled run of K1 (the reactions' stages and the owner's update inside
  the jitted step);
- its twin without the label owner, the only compiled check that groups leave every physical field
  bit for bit.
The compiled rows were first in tests/unit/test_neutral_arrival_labels.py's world, whose quiet
re-measure then passed 80 s (115.75 s on CPU 7, 29 November 2026), so by D437 ruling 5 they are in
a world of their own (validation/labels/group_fixtures.example): G-X + H <-> G + H-X, passive at
k_f = 1 /s and equal potentials, in the 1 pL cell (1 fmol each: FR-58's example) and at the 1 pL
outside node (G-X and G 1 fmol, H and H-X 3), so every amount stays at its start. X is on G-X and
H-X; Y, G's own body, on G-X and G. All of each label starts on G-X.

- Every physical field, observation and diagnostic of the labelled run is the twin's, bit for bit
  (amounts, heat, work and the net extent among them).
- At 1 s each group's label on each carrier is §10's frozen scheme value at rounding, at both nodes,
  and within its stated size of the analytic curve; after the first step (N10), 0.01538338519923046.
- Each label's total stays 1 fmol within the rounding class, 32 (S + 8) u times the copies; the
  exchange's net extent is exactly 0; every closure is at rounding.
- The readout (cells.assays.group_amounts) gives the same copies from the saved columns.
"""

import copy

import numpy as np
import pytest

from cells.assays.group_amounts import group_amounts
from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from cells.operators import species_labels as sl
from tests.unit.test_neutral_arrival_labels import EPS, same_physics
from validation.labels import group_fixtures as gf

FIRST, END = 1 / 64, 1.0
# §10's frozen values (fmol): the scheme's own, SSPRK(3,3) at 128 half-steps of 1/128 s, and the
# analytic exchange curve beside them (fr58-design-20261125/probe/reference.py, 60 digits).
FROZEN = {
    ("X", "HX", "cell_0"): (0.43233238016329959, 0.43233235838169365),
    ("Y", "G", "cell_0"): (0.43233238016329959, 0.43233235838169365),
    ("X", "HX", "ecs_0"): (0.73626334247154521, 0.73626327083344936),
    ("Y", "G", "ecs_0"): (0.49876065704460395, 0.49876062391166682),
}
FIRST_STEP = 0.01538338519923046  # N10: X on H-X in the cell after one step (two half-steps).


@pytest.fixture(scope="module")
def runs():
    raw, groups = gf.example(nodes=gf.BOTH, end=END, dt=1 / 64)
    raw["experiment"]["observation_times"] = [0.0, FIRST, END]
    labelled = gf.with_groups(raw, groups)
    spec = parse_spec(labelled)
    plain = copy.deepcopy(labelled)
    plain["model"]["operators"] = [o for o in plain["model"]["operators"] if o["law"] != gf.LAW]
    plain["experiment"].pop("label_arrivals")
    return spec, run(spec), run(parse_spec(plain))


def test_groups_leave_every_physical_record_of_the_unlabelled_run(runs):
    """The twin: amounts, heat, work, the net extent and every other field, observation and
    diagnostic, bit for bit; the labelled run adds only the label owner's fields."""
    _, labelled, plain = runs
    same_physics(labelled, plain)


def test_groups_hold_their_frozen_values_totals_and_first_arrival(runs):
    """At 1 s and after the first step, at both nodes (module docstring)."""
    spec, labelled, _ = runs
    obs = labelled.observations
    (owner,) = [d for o, d, _ in cs.entries(spec) if o.LABEL_OWNER]
    (network,) = [d for o, d, _ in cs.entries(spec) if o.LAW_ID == gf.REACTIONS]
    rows = [r.id for r in sl.labelled_rows(owner)]
    ids = list(spec.model.species_ids)
    nodes = {
        "cell_0": ("amount", "label_share", 0),
        "ecs_0": ("extracellular_amount", "label_outside_share", 1),
    }

    def copies(group, carrier, node, row):
        amount, share, k = nodes[node]
        n = np.asarray(getattr(obs, amount))[row, ids.index(carrier), k]
        return n * np.asarray(getattr(obs, share))[row, rows.index(f"{group}/{carrier}"), 1, k]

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
    for (group, carrier, node), (scheme, analytic) in FROZEN.items():
        value = copies(group, carrier, node, -1)
        assert value == pytest.approx(scheme, rel=1e-12, abs=1e-15), (group, carrier, node)
        assert abs(value - analytic) < 1e-7, (group, carrier, node)  # Third order at 1/64 s.
        side = "cells" if node == "cell_0" else "outside"
        assert readout["groups"][group]["carriers"][carrier][side][node]["tracer"][-1] == value
    assert copies("X", "HX", "cell_0", 1) == pytest.approx(FIRST_STEP, rel=1e-12, abs=1e-17)
    u, steps = 2.0**-53, 128
    for group, carriers in (("X", ("GX", "HX")), ("Y", ("GX", "G"))):
        for node in nodes:
            total = sum(copies(group, c, node, slice(None)) for c in carriers)
            assert np.all(np.abs(total - 1.0) <= 32 * (steps + 8) * u), (group, node)
    routes = [f"{r.reaction}:{r.node}" for r in network.routes]
    extent = np.asarray(obs.reaction_extent_fmol)[-1]
    assert all(extent[k] == 0.0 for k, r in enumerate(routes) if r.startswith("swap:"))
    assert np.all(np.asarray(obs.label_closure_relative) <= 64 * EPS)
