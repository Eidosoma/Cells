"""D327's sequence sweep for cells.operator.liquid_routing@1 (host only: structure checks and
parses; nothing is run).

**Origin.** Ported from validation/fr64/d327_probe.py (FR-64's port of FR-65's scratch tools,
/mnt/workspaces/Cells/fr65-coupling-20261126/probe/), in FR-65's focus form: every ordered sequence
of one to three registered operators that holds the focus operator, here the router, on @3's bare
adapter (pump_composite.structure_errors). At a base tree the router is not registered, so every
sequence it admits there is new: the router lands second for every pair (D327).

**With data.** Most of the router's rules act at the definition, so each catalogue world (crossrev's
sets and the latest changes' worlds, built by FR-64's probe) is also parsed with the router added in
two minimal forms at its first finite node: an event form (a quarter of the node exchanged with a
sink and an inlet, at the world's own levels) and a flow form (an inlet through the node into a
collector, at a throughput of 0.05). A world in a frozen family's form is parsed as the composition
it rewrites to. Each outcome is recorded: it parses, or it is refused by the router's name
(liquid_routing.refusal_name) or by another check's words, or it is not tried: a world with no
finite outside node (most held-bath worlds) or no grid time inside its run, so that the sweep is no
evidence for its pairs. Each world that parses with the router is a pair the landing carries with a
check, and each refusal is the check.

Runs against a checkout or a frozen snapshot, and records its revision and its dirty files:
    python validation/liquid_routing/d327_sweep.py <checkout> <out.json>
"""

import copy
import itertools
import json
import sys
import time

FOCUS = "cells.operator.liquid_routing@1"


def outcome(raw):
    """'parses', or [class, message] of the refusal (FR-64's classes, the router's name first)."""
    from cells.definitions.specs import parse_spec
    from cells.operators import liquid_routing as lr

    try:
        parse_spec(copy.deepcopy(raw))
        return "parses"
    except Exception as error:  # Recorded with its class: the sweep parses, it never runs.
        message = f"{type(error).__name__}: {error}"
        name = lr.refusal_name(message)
        return [f"the router: {name}" if name else "another check", message[:400]]


NO_NODE = "not tried: the world has no finite outside node"
NO_TIME = "not tried: the world has no grid time inside its run for the event"


def routed(raw, form):
    """raw (a composition) with the router's minimal `form` at its first finite node, or the reason
    it is not tried (NO_NODE, NO_TIME)."""
    from cells.definitions import pump_composite_spec as composite_spec
    from cells.operators import liquid_routing as lr

    raw = copy.deepcopy(raw)
    if "operators" not in raw["model"]:
        raw = composite_spec.frozen_definition(raw)
    m, e, x = raw["model"], raw["experiment"], raw["execution"]
    finite = [c for c in m["extracellular"] if not c.get("reservoir")]
    if not finite:
        return NO_NODE
    node = finite[0]
    neutral = [s["id"] for s in m["species"] if s["valence"] == 0]
    volume = node["volume_pL"]
    dt, end = x["dt"], e["end_time"]
    level = {s: max(node["initial_amount_fmol"].get(s, 0.0) / volume, 1e-12) for s in neutral}
    if form == "event":
        holders = dict(inlets=["sweep_in"], sinks=["sweep_out"], collectors=[])
        links = [(node["id"], "sweep_out"), ("sweep_in", node["id"])]
        steps = max(1, round(end / dt / 2))
        if not 0 < steps * dt < end:
            return NO_TIME
        events = [
            dict(
                time=steps * dt,
                portions=[
                    {"from": node["id"], "to": "sweep_out", "fraction": 0.25},
                    {"from": "sweep_in", "to": node["id"], "fraction": 0.25},
                ],
            )
        ]
        flows = []
    else:
        holders = dict(inlets=["sweep_in"], sinks=[], collectors=["sweep_k"])
        links = [("sweep_in", node["id"]), (node["id"], "sweep_k")]
        rate = 0.1 * volume / dt  # A throughput of 0.05.
        flows = [
            {"from": a, "to": b, "schedule": [dict(time=0.0, rate_pL_per_s=rate)]} for a, b in links
        ]
        events = []
    m["operators"].append(
        dict(
            law=FOCUS,
            nodes=[node["id"]],
            links=[{"from": a, "to": b} for a, b in links],
            ions="same_as_compartment",
            **holders,
        )
    )
    e[lr.INLETS_KEY] = [
        dict(inlet="sweep_in", species=s, schedule=[dict(time=0.0, concentration_mM=level[s])])
        for s in neutral
    ]
    e[lr.FLOWS_KEY] = flows
    e[lr.EVENTS_KEY] = events
    return raw


def main(checkout, out_path):
    sys.path[:0] = [checkout + "/src", checkout]
    from cells.models import pump_composite_adapter as adapter
    from cells.operators import OPERATORS
    from validation.fr64 import d327_probe as probe

    started = time.time()
    laws = list(OPERATORS)
    record = dict(**probe.identity(checkout), focus=FOCUS, registered=FOCUS in laws)
    if FOCUS in laws:
        sequences = [s for n in (1, 2, 3) for s in itertools.permutations(laws, n) if FOCUS in s]
        admitted = probe.admitted(adapter, sequences)
        record["bare_adapter"] = dict(
            checked=len(sequences),
            admitted=len(admitted),
            pairs=sorted([list(s) for s in admitted if len(s) == 2]),
            triples=len([s for s in admitted if len(s) == 3]),
        )
    sets, failed = probe.catalogue()
    record["catalogue_failed"] = failed
    worlds = {}
    for set_name, members in sets.items():
        for name, raw in members.items():
            key = f"{set_name}/{name}"
            composed = raw if "operators" in raw["model"] else None
            operators = sorted(
                d["law"] for d in (composed or {"model": {"operators": []}})["model"]["operators"]
            )
            row = dict(operators=operators, alone=outcome(raw))
            if FOCUS in laws:
                for form in ("event", "flow"):
                    with_router = routed(raw, form)
                    row[form] = (
                        with_router if isinstance(with_router, str) else outcome(with_router)
                    )
            worlds[key] = row
    record["catalogue"] = worlds
    if FOCUS in laws:
        parses = {
            form: sorted(k for k, r in worlds.items() if r.get(form) == "parses")
            for form in ("event", "flow")
        }
        record["parses_with_the_router"] = parses
        names = {}
        for row in worlds.values():
            for form in ("event", "flow"):
                found = row.get(form)
                if isinstance(found, list):
                    names[found[0]] = names.get(found[0], 0) + 1
        record["refusals_by_class"] = dict(sorted(names.items()))
    record["seconds"] = round(time.time() - started, 1)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=1)
    print(record["revision"][:8], len(worlds), "catalogue worlds;", record["seconds"], "s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
