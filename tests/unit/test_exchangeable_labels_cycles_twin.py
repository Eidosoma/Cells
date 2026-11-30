"""FR-58's option (b), the compiled twin (docs/EXCHANGEABLE_LABEL_DESIGN.md §7.1 and §18; claim 1 of
IA2's list): host_p_world's three bodies as complete-cycle groups (validation/labels/
cycle_fixtures.py) and the same world with the label owner removed, every physical field,
observation and diagnostic bit for bit over 64 steps.

Seconds and reason (D224): about 95 s in two compiles, so tier 3 (the lead's ruling (C'), 30
November 2026): the labelled run (49.55 s measured cold) and the twin (44.66 s). It is the only
compiled check that option (b)'s groups leave every physical field bit for bit. Planted (P15), one
ulp written into a carrier's amount fails same_physics, as L1's twin shows (D224: no second plant
compile).
"""

import pytest

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from tests.unit.test_neutral_arrival_labels import same_physics
from validation.labels import cycle_fixtures as cf


@pytest.fixture(scope="module")
def twins():
    labelled = run(parse_spec(cf.bodies_world(steps=64)))
    plain = run(parse_spec(cf.bodies_world(steps=64, groups=[])))
    return labelled, plain


def test_complete_cycle_groups_leave_every_physical_record_of_the_unlabelled_run(twins):
    """Amounts, heat, work, the cycles and their one-way records, and every other field,
    observation and diagnostic, bit for bit; the labelled run adds only the label owner's
    fields."""
    labelled, plain = twins
    same_physics(labelled, plain)
