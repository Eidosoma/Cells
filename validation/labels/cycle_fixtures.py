"""FR-58's option (b) worlds (docs/EXCHANGEABLE_LABEL_DESIGN.md §16 and §18): groups that state
complete cycles, carried by K4 inside the inner step, for tests/unit/test_exchangeable_labels.py,
tests/unit/test_exchangeable_labels_cycles.py and its twin, and D327's probe.

**Registered laws only** (the lead's ruling 3 (b), 30 November 2026). The one world in the
checkout with the one-end cycle laws is tests/unit/test_mito_cycle_laws.py's host_p_world, run
in the composite. Its laws need its closure: c3 reads Pi's total, which only a closure gives, and
without the closure the stored rows are not a valid state. So the engine path runs there, with the
three bodies that close in it as groups:
- the NAD body, NADH and NAD, converted at N by complex I and the held reductant supply;
- the Q body, Q and QH2, at N by complexes I and III;
- cytochrome c's, both forms, at P (the lumen) by complexes III and IV.

**Test inputs, not claims** (the lead's ruling (C')): c1, c3, c4 and dh run at BODIES_CAPACITY,
3e-12 fmol/s, the other five populations as the world declares them. The initial domain holds up to
about 6.2e-11 fmol/s, and the first step fails at 3e-11. 3e-12 holds every one of 64 steps and
moves the bodies' labels 1.6e-6 to 1.4e-4 of their pools over them, far above rounding
(fr58-l2-build-20261130/probe/capacity_check.out, pools.out).
"""

import copy

from cells.definitions import pump_composite_spec as cs
from tests.unit import test_mito_cycle_laws as mt

LAW = "cells.operator.neutral_arrival_labels@1"
LABELS = ["base", "tracer"]
BODIES_CAPACITY = 3e-12  # fmol/s (the module docstring).
BODY_POPULATIONS = ("c1", "c3", "c4", "dh")


def carrier(species, start=(), copies=1, cid=None):
    """A carrier, all tracer at the nodes `start` and base elsewhere."""
    out = dict(species=species, copies=copies,
               initial=[dict(node=node, shares={"tracer": 1.0}) for node in start])  # fmt: skip
    if cid is not None:
        out["id"] = cid
    return out


def group(gid, carriers, *, cycles="complete", conversions=None):
    out = dict(id=gid, moiety=None, labels=list(LABELS), carriers=list(carriers))
    if cycles is not None:
        out["cycles"] = cycles
    if conversions:
        out["conversions"] = copy.deepcopy(list(conversions))
    return out


def bodies():
    """The three bodies as groups, each labelled on one carrier where its conversions run."""
    return [
        group("nad", [carrier("NADH", ["cell_0"]), carrier("NAD")]),
        group("q", [carrier("Q", ["cell_0"]), carrier("QH2")]),
        group("cytc", [carrier("cytc_red", ["lumen_0"]), carrier("cytc_ox")]),
    ]


def bodies_world(*, steps=64, groups=None, one_way=True, laws=None, closure=True,
                 capacity=BODIES_CAPACITY):  # fmt: skip
    """host_p_world in the composite with the label owner's groups (bodies() by default; [] for
    none, the twin without the owner), c1, c3, c4 and dh at `capacity`, each with FR-50's one-way
    records where one_way, over `steps` of the world's dt. laws: host_p_world's populations to keep
    (all by default); closure False drops its closure (parse-only refusal rows: c1 and c4 parse
    without it, though no step holds)."""
    raw = mt.host_p_world(laws=laws)
    model = raw["model"]
    if not closure:
        model.pop("stage_reads", None)
    for t in model["transporters"]:
        if t["id"] in BODY_POPULATIONS:
            t["capacity_fmol_s"] = capacity
            if one_way:
                t["one_way"] = True
    world = cs.frozen_definition(raw)
    chosen = bodies() if groups is None else groups
    if chosen:
        world["model"]["operators"] = [dict(law=LAW, groups=copy.deepcopy(chosen))]
        world["experiment"]["label_arrivals"] = []
    dt = world["execution"]["dt"]
    world["experiment"]["end_time"] = steps * dt
    world["experiment"]["observation_times"] = [0.0, steps * dt]
    return world


def light_world(groups, laws=("c1", "c4")):
    """For parse-only refusal rows: host_p_world without its closure, with the populations `laws`
    alone (c1 and c4 parse without it, c3 and dh do not), and `groups`."""
    return bodies_world(steps=1, groups=groups, one_way=False, laws={k: mt.ALL[k] for k in laws},
                        closure=False)  # fmt: skip
