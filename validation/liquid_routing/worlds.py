"""Liquid routing's worlds: the engine definition of one run of liquid-routing-v1 (FR-54, FR-57), from its world block.

The registered comparison is docs/LIQUID_ROUTING_PROTOCOL.md. Its spec folder, validation/liquid_routing/spec/, holds
the world blocks: inputs.json, SPEC.md §1, and amendment 5's list of the inputs SPEC does not explain. From a block
in that schema and a run's step and heat, `build` makes the definition the engine parses:
- the engine models, cells.model.resolved_pump_composite@1 over cells.model.resolved_pump_tissue@3, with the solver
  cells.solver.imex_ars222_face_electromigration@1;
- the faces, cells.route.logmean_electrodiffusion@1, under the default face heat or, for an exact run,
  cells.heat.exact_free_energy_heat@1;
- the operators the block declares: cells.operator.liquid_routing@1 (links, inlets, collectors, exchanges,
  deliveries), cells.operator.neutral_arrival_labels@1 (labels) and cells.operator.site_occupancy@1 (sites).
`echo` reads the block's form back from a definition, the one the engine parsed and ran (TABLE.md §3, `inputs`).
Nothing here runs a world or forms a value the engine computes.

**The held host** (SPEC §1: "Anything else in the engine's world (ions, a quiescent cell) is held"):
- one quiescent cell, cell_0 (1 pL), whose wall patch faces a held bath, bath (1 pL);
- a contact patch from the cell to each node of the block, so that every node lies in the bath's capacitor
  component, as the fixtures' worlds have it (validation/tissue/secreted_species_fixtures.world);
- every patch at zero permeability, every face at zero ion diffusivity, and every compartment at the bath's ion
  composition with a zero charge anchor (the fixtures' quiescent ions). So no ion moves.

**The neutral species** are the block's (T, U, L), each declared by the engine's species helper
(cells.registry.inventory_species) at SPEC §0's trace, 1e-12 mM, wherever the block declares nothing (the cell and
the bath). At the block's nodes each amount is declared as written: the helper's c V can miss it by an ulp. Each
species takes the fixtures' material floor, 1e-20 fmol.

**A face** of the block, [a, b, {species: PA pL/s}], is declared with area 1e-10 m^2 and length 1e-5 m, as the
faces' booking world has them (tests/unit/test_heat_bookings.py), and a diffusivity PA L / (A 1e15) per species, so
that the engine's D A / L is PA in m^3/s. `echo` reads PA back as D A / L x 1e15.

**The composition** (the lead's working proposal, 28 November 2026, until the strings note):
- the router where the block declares a link, an inlet, a collector or an event, and `router` is true (a run whose
  variant is "no router" builds with it false, amendment 4 item 3);
- the label owner where it declares labels, and the site operator where it declares sites;
- no operator otherwise (arm 1, the two expected stops and N-none).

`router_parts` holds the router's declaration form, builder A's A1
(/mnt/workspaces/Cells/liquid-routing-build-20261128/A-FORMS-2026-11-28.md), and `router_echo` reads it back.
"""

import copy
import math

from cells.definitions import pump_composite_spec as cs
from cells.registry.inventory_species import add_inventory_species
from validation.tissue import secreted_species_fixtures as fx
from validation.tissue import site_occupancy_fixtures as sfx

ROUTER = "cells.operator.liquid_routing@1"
LABELS = "cells.operator.neutral_arrival_labels@1"
SITES = "cells.operator.site_occupancy@1"
WASH = "cells.operator.scheduled_compartment_wash@1"
COMPOSITE = "cells.model.resolved_pump_composite@1"
INNER = "cells.model.resolved_pump_tissue@3"
SOLVER = "cells.solver.imex_ars222_face_electromigration@1"
FIELD_SOLVER = "cells.solver.capacitive_reduction_gauged_damped_newton@2"  # The fixtures' (fx.world).
FACE_LAW = "cells.route.logmean_electrodiffusion@1"
EXACT_HEAT = "cells.heat.exact_free_energy_heat@1"
HEAT_BOOKINGS_KEY = "heat_bookings"  # cells.definitions.surface_pump_v3_spec.HEAT_BOOKINGS_KEY.

TRACE_mM = 1e-12  # SPEC §0: the concentration of a species where nothing else is declared.
FLOOR_FMOL = fx.FLOOR_FMOL  # The fixtures' species material floor, 1e-20 fmol.
CELL, BATH = "cell_0", "bath"  # The held host's cell and bath.
HOST_VOLUME_PL = 1.0
FACE_AREA_M2, FACE_LENGTH_M = 1e-10, 1e-5
PL_PER_M3 = 1e15

KEYS = ("collectors", "end_s", "events", "faces_pL_per_s", "inlets_mM", "labels", "links_pL_per_s", "outputs_s",
        "sites", "start_fmol", "temperature_K", "volumes_pL")  # fmt: skip
ECHOED = tuple(k for k in KEYS if k != "outputs_s") + ("step_s",)  # TABLE §3: `inputs`, without outputs_s.
GRID_RTOL = 1e-12  # A time lies on the grid where t / h is an integer within this (SPEC §0, C7's matching).


class WorldError(ValueError):
    """A block this module cannot build: a harness condition, never an engine refusal."""


# ------------------------------------------------------------------ the block's reading


def neutral_species(block):
    """The block's neutral species, sorted: every species it names at a node, an inlet, a face, an exchange's
    buffer, its labels or its sites."""
    names = set(block["start_fmol"])
    for inlet in block["inlets_mM"].values():
        names |= set(inlet)
    for _, _, permeance in block["faces_pL_per_s"]:
        names |= set(permeance)
    for event in block["events"]:
        names |= set(event.get("buffer_mM", {}))
    if block.get("labels"):
        names.add(block["labels"]["species"])
    if block.get("sites"):
        names.add(block["sites"]["ligand"])
    return sorted(names)


def end_time(block, step_s):
    """The block's horizon: `end_s`, or the step where it is "one step" (SPEC §1, arm 1)."""
    end = block["end_s"]
    return float(step_s) if end == "one step" else float(end)


def steps(block, step_s):
    """The grid's count of steps (TABLE §3 `steps`, R7: the declared grid's, whatever completed)."""
    end = end_time(block, step_s)
    count = round(end / step_s)
    if count < 1 or abs(count * step_s - end) > GRID_RTOL * end:
        raise WorldError(f"the step {step_s!r} does not divide the horizon {end!r}")
    return count


def on_grid(t, step_s):
    """t's index on the grid of step_s, or None where the step does not divide it."""
    k = round(t / step_s)
    return k if abs(k * step_s - t) <= GRID_RTOL * max(abs(t), step_s) else None


def output_times(block, step_s):
    """The run's outputs after t = 0 (SPEC §2: its world's times that its step divides), in order."""
    count = steps(block, step_s)
    outputs = block["outputs_s"]
    if outputs == "one step":
        return [float(step_s)]
    if outputs == "every step":
        return [k * step_s for k in range(1, count + 1)]
    return [float(t) for t in outputs if on_grid(t, step_s) is not None]


def needs_router(block):
    return bool(block["links_pL_per_s"] or block["inlets_mM"] or block["collectors"] or block["events"])


def composition(block, *, router=True):
    """The operator IDs `build` declares, sorted (TABLE §3 `operators`; the builder's reading: the laws of the
    composite's declared operators, the composite's and the inner model's IDs not among them)."""
    laws = []
    if router and needs_router(block):
        laws.append(ROUTER)
    if block.get("labels"):
        laws.append(LABELS)
    if block.get("sites"):
        laws.append(SITES)
    return sorted(laws)


# ------------------------------------------------------------------ the definition


def _host(block, step_s, end, nodes):
    """The @3 definition of the held host and the block's nodes, with the ions only (secreted_species_fixtures'
    quiescent form), turned into the composite."""
    cell = fx._node(CELL, HOST_VOLUME_PL, outside=False)
    outside = [fx._node(BATH, HOST_VOLUME_PL, reservoir=True)] + [
        fx._node(n, float(block["volumes_pL"][n])) for n in nodes
    ]
    membranes = [fx._patch(f"wall_{CELL}", CELL, BATH, fx.WALL_AREA_M2, fx.WALL_C_F)]
    membranes += [fx._patch(f"contact_{n}", CELL, n, fx.CONTACT_AREA_M2, fx.CONTACT_C_F) for n in nodes]
    faces = [
        dict(id=face_id(a, b), sender=a, receiver=b, area_m2=FACE_AREA_M2, length_m=FACE_LENGTH_M,
             diffusivity_m2_per_s={s: 0.0 for s, _ in fx.ION_SPECIES}, law=FACE_LAW)
        for a, b, _ in block["faces_pL_per_s"]
    ]  # fmt: skip
    always = [dict(time=0.0, availability=1.0)]
    observed = [0.0, *output_times(block, step_s)]
    raw = dict(
        schema_version=1,
        model=dict(
            id=INNER,
            temperature_K=float(block["temperature_K"]),
            species=[dict(id=s, valence=z) for s, z in fx.ION_SPECIES],
            cells=[cell],
            extracellular=outside,
            membranes=membranes,
            junctions=[],
            faces=faces,
            closure=dict(
                law="cells.field_closure.resolved_capacitor_components_current_continuity@1",
                gauge_reference=None,
            ),
            channels=[],
        ),
        experiment=dict(
            end_time=end,
            observation_times=sorted(set(observed) | {end}),
            membrane_controls=[dict(membrane_id=p["id"], schedule=copy.deepcopy(always)) for p in membranes],
            junction_controls=[],
            pump_controls=[],
            calcium_pump_controls=[],
            channel_controls=[],
        ),
        execution=dict(
            dt=float(step_s),
            capacity=1,
            extracellular_capacity=len(outside),
            membrane_capacity=len(membranes),
            edge_capacity=0,
            face_capacity=max(1, len(faces)),
            channel_capacity=0,
            backend="cpu",
            jit=True,
            precision="float64",
            solver=SOLVER,
            field_solver=FIELD_SOLVER,
            max_steps=int(math.ceil(end / step_s)) + 8,
            max_trace_bytes=2**31,
            material_balance_atol_fmol={s: 1e-10 for s, _ in fx.ION_SPECIES},
        ),
    )
    return cs.frozen_definition(raw)


def face_id(a, b):
    return f"face_{a}_{b}"


def _species(raw, block, nodes):
    """Each neutral species at the trace everywhere, then at the block's amounts at its nodes, and at its declared
    diffusivity on each face (0.0 where the face does not name it)."""
    for s in neutral_species(block):
        raw = add_inventory_species(raw, s, trace_mM=TRACE_mM, diffusivity_m2_per_s=1.0, floor_fmol=FLOOR_FMOL)
        given = block["start_fmol"].get(s, {})
        missing = sorted(set(nodes) - set(given))
        if missing:
            raise WorldError(f"the block declares no amount of {s} at nodes {missing}")
        for node in raw["model"]["extracellular"]:
            if node["id"] in given:
                node["initial_amount_fmol"][s] = float(given[node["id"]])
    faces = {face_id(a, b): permeance for a, b, permeance in block["faces_pL_per_s"]}
    for face in raw["model"]["faces"]:
        for s in neutral_species(block):
            pa = float(faces[face["id"]].get(s, 0.0))
            face["diffusivity_m2_per_s"][s] = pa * FACE_LENGTH_M / (FACE_AREA_M2 * PL_PER_M3)
    return raw


def _labels(raw, labels):
    if labels["names"][0] != labels["base"]:
        raise WorldError("a label block's base is the first of its names (the label owner's base)")
    out = copy.deepcopy(raw)
    out["model"]["operators"].append(dict(law=LABELS, species=[dict(
        id=labels["species"], labels=list(labels["names"]),
        initial=[dict(node=n, shares=dict(s)) for n, s in labels["start_shares"].items()])]))  # fmt: skip
    out["experiment"]["label_arrivals"] = []  # Every arrival joins the base (SPEC §1 declares no window).
    return out


SITE_POPULATION = "S_sites"


def _sites(raw, sites):
    """The site population at its node (FR-28's node-owned sites), every site accessible, its ligand's trace SPEC
    §0's, its binding multiplier 1 throughout."""
    population = sfx.population(
        SITE_POPULATION,
        node=sites["node"],
        copies=float(sites["copies"]),
        sites_per_copy=int(sites["sites_per_copy"]),
        alpha=1.0,
        k_on=float(sites["k_on_per_mM_s"]),
        k_off=float(sites["k_off_per_s"]),
        theta0=float(sites["start_occupancy"]),
        unit="S_site",
    )
    population["ligand"] = sites["ligand"]
    return sfx.with_site_occupancy(raw, [population], ligands=[sfx.ligand(trace_mM=TRACE_mM, species=sites["ligand"])])


BUFFER, SAMPLE = "buffer", "sample"  # An exchange's buffer inlet and its sink (A1's worked form).
ROUTER_KEYS = ("liquid_routing_inlets", "liquid_routing_flows", "liquid_routing_events")  # A1's experiment keys.
IONS_SAME = "same_as_compartment"


def _link(links, a, b):
    if {"from": a, "to": b} not in links:
        links.append({"from": a, "to": b})


def router_parts(block):
    """(the router's operator block, its three schedules) for the block (builder A's A1 forms,
    /mnt/workspaces/Cells/liquid-routing-build-20261128/A-FORMS-2026-11-28.md):
    - a link of `links_pL_per_s` is a link with its flow schedule;
    - an inlet of `inlets_mM` declares every neutral species of the world, its schedule as written;
    - an exchange {node, fraction, buffer_mM} at t is the wash form: the portions {node -> sample, fraction} and
      {buffer -> node, fraction} in the router's event at t, its buffer an inlet holding the buffer's composition
      from t = 0 (one inlet per distinct buffer: buffer, buffer_1, ...), its sample the router's one sink;
    - a delivery {inlet, to, volume_pL} at t is the portion {inlet -> to, volume_pL};
    - events at one instant are one event, in the block's order;
    - the router's nodes are the block's nodes a link touches, in the block's order (F7's S is not one)."""
    species = neutral_species(block)
    links, flows, inlets, entries, sinks = [], [], list(block["inlets_mM"]), [], []
    for a, b, schedule in block["links_pL_per_s"]:
        _link(links, a, b)
        flows.append({"from": a, "to": b,
                      "schedule": [{"time": float(t), "rate_pL_per_s": float(q)} for t, q in schedule]})  # fmt: skip
    for inlet, given in block["inlets_mM"].items():
        if sorted(given) != species:
            raise WorldError(f"inlet {inlet} declares {sorted(given)}, not every neutral species {species}")
        for s in species:
            entries.append({"inlet": inlet, "species": s,
                            "schedule": [{"time": float(t), "concentration_mM": float(c)} for t, c in given[s]]})  # fmt: skip
    buffers, timed = {}, {}
    for event in block["events"]:
        t = float(event["time_s"])
        if event["kind"] == "exchange":
            if sorted(event["buffer_mM"]) != species:
                raise WorldError(f"an exchange's buffer declares {sorted(event['buffer_mM'])}, not {species}")
            composition = tuple((s, float(event["buffer_mM"][s])) for s in species)
            if composition not in buffers:
                buffers[composition] = BUFFER if not buffers else f"{BUFFER}_{len(buffers)}"
            inlet, node, f = buffers[composition], event["node"], float(event["fraction"])
            sinks = [SAMPLE]
            _link(links, node, SAMPLE)
            _link(links, inlet, node)
            portions = [{"from": node, "to": SAMPLE, "fraction": f}, {"from": inlet, "to": node, "fraction": f}]
        elif event["kind"] == "delivery":
            _link(links, event["inlet"], event["to"])
            portions = [{"from": event["inlet"], "to": event["to"], "volume_pL": float(event["volume_pL"])}]
        else:
            raise WorldError(f"an event of kind {event['kind']!r}")
        timed.setdefault(t, []).extend(portions)
    for composition, inlet in buffers.items():
        if inlet in inlets:
            raise WorldError(f"the exchange's buffer inlet {inlet!r} is a name the block uses")
        inlets.append(inlet)
        entries += [{"inlet": inlet, "species": s, "schedule": [{"time": 0.0, "concentration_mM": c}]}
                    for s, c in composition]  # fmt: skip
    touched = {end for link in links for end in (link["from"], link["to"])}
    nodes = [n for n in block["volumes_pL"] if n in touched]
    operator = dict(law=ROUTER, nodes=nodes, inlets=inlets, sinks=sinks, collectors=list(block["collectors"]),
                    links=links, ions=IONS_SAME)  # fmt: skip
    events = [{"time": t, "portions": portions} for t, portions in sorted(timed.items())]
    return operator, dict(zip(ROUTER_KEYS, (entries, flows, events), strict=True))


def router_block(block, raw):
    """`raw` with the router's declaration and schedules for the block (router_parts)."""
    out = copy.deepcopy(raw)
    operator, schedules = router_parts(block)
    out["model"]["operators"].append(operator)
    out["experiment"].update(schedules)
    return out


def build(block, *, step_s, heat, router=True):
    """The raw definition of a run of `block` at `step_s` under `heat` ("exact" or "default"); `router` false
    leaves the router out (the variant "no router")."""
    block = copy.deepcopy(block)
    if set(block) != set(KEYS) and set(block) != set(KEYS) | {"compare_s"}:
        raise WorldError(f"a world block holds {sorted(KEYS)} (and compare_s), not {sorted(block)}")
    if heat not in ("exact", "default"):
        raise WorldError(f"heat is exact or default, not {heat!r}")
    if not router:
        block = no_router(block)
    end = end_time(block, step_s)
    nodes = list(block["volumes_pL"])
    raw = _host(block, step_s, end, nodes)
    raw = _species(raw, block, nodes)
    if heat == "exact" and block["faces_pL_per_s"]:
        raw["model"][HEAT_BOOKINGS_KEY] = {"faces": EXACT_HEAT}
    if needs_router(block):
        raw = router_block(block, raw)
    if block.get("labels"):
        raw = _labels(raw, block["labels"])
    if block.get("sites"):
        raw = _sites(raw, block["sites"])
    return raw


def no_router(block):
    """The block of a "no router" run (amendment 4 item 3): no link, inlet or collector, otherwise the world's."""
    out = copy.deepcopy(block)
    out["links_pL_per_s"], out["inlets_mM"], out["collectors"] = [], {}, []
    return out


# ------------------------------------------------------------------ the echo


def _operator(definition, law):
    found = [op for op in definition["model"].get("operators", []) if op.get("law") == law]
    return found[0] if found else None


def echo(definition):
    """The block's form read back from `definition` (TABLE §3 `inputs`): the world block without outputs_s and
    compare_s, with step_s, and end_s a number. Only the block's own nodes and neutral species are read: the held
    host is left out (SPEC §1)."""
    m, e, x = definition["model"], definition["experiment"], definition["execution"]
    neutral = [s["id"] for s in m["species"] if s.get("valence", 0) == 0]
    nodes = [n for n in m["extracellular"] if n["id"] != BATH]
    faces = []
    for f in m.get("faces", []):
        factor = f["area_m2"] / f["length_m"] * PL_PER_M3
        faces.append([f["sender"], f["receiver"], {s: f["diffusivity_m2_per_s"][s] * factor for s in neutral}])
    labels = None
    block = _operator(definition, LABELS)
    if block is not None:
        (species,) = block["species"]
        labels = dict(base=species["labels"][0], names=list(species["labels"]), species=species["id"],
                      start_shares={i["node"]: dict(i["shares"]) for i in species["initial"]})  # fmt: skip
    sites = None
    block = _operator(definition, SITES)
    if block is not None:
        (population,) = block["populations"]
        sites = dict(copies=population["copies"], k_off_per_s=population["dissociation_rate_per_s"],
                     k_on_per_mM_s=population["association_rate_per_mM_per_s"], ligand=population["ligand"],
                     node=population["owner"]["node"], sites_per_copy=population["sites_per_copy"],
                     start_occupancy=population["initial_occupancy"])  # fmt: skip
    routed = router_echo(definition)
    return dict(
        collectors=routed["collectors"],
        end_s=e["end_time"],
        events=routed["events"],
        faces_pL_per_s=faces,
        inlets_mM=routed["inlets_mM"],
        labels=labels,
        links_pL_per_s=routed["links_pL_per_s"],
        sites=sites,
        start_fmol={s: {n["id"]: n["initial_amount_fmol"][s] for n in nodes} for s in neutral},
        temperature_K=m["temperature_K"],
        volumes_pL={n["id"]: n["volume_pL"] for n in nodes},
        step_s=x["dt"],
    )


ECHO_RTOL = 1e-12  # CRITERIA §4's first row: numbers to 1e-12 relative, exact zeros.


def expected_echo(block, step_s):
    """The echo a run of `block` at `step_s` should give (TABLE §3 `inputs`)."""
    out = {k: copy.deepcopy(v) for k, v in block.items() if k not in ("outputs_s", "compare_s")}
    out["step_s"] = float(step_s)
    out["end_s"] = end_time(block, step_s)
    return out


def _numbers_agree(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if a == 0 or b == 0:
        return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    return abs(a - b) <= ECHO_RTOL * max(abs(a), abs(b))


def departures(echo_value, expected, path=""):
    """The paths at which an echo departs from its expected form, by R1's reading (links a set of ordered pairs,
    faces a set of unordered pairs, a JSON 4 equal to 4.0, null equal to [] for events), numbers to ECHO_RTOL
    relative and zeros exact. It names paths, never values."""
    if path == "" and isinstance(expected, dict):
        if set(echo_value) != set(expected):
            return [f"/{k}" for k in sorted(set(echo_value) ^ set(expected))]
        out = []
        for key in sorted(expected):
            a, b = echo_value[key], expected[key]
            if key == "events" and not a and not b:
                continue
            if key == "links_pL_per_s":
                a = sorted(a, key=lambda link: (link[0], link[1]))
                b = sorted(b, key=lambda link: (link[0], link[1]))
            elif key == "faces_pL_per_s":
                a = sorted(([*sorted(f[:2]), f[2]] for f in a), key=lambda f: f[:2])
                b = sorted(([*sorted(f[:2]), f[2]] for f in b), key=lambda f: f[:2])
            out += departures(a, b, f"/{key}")
        return out
    if isinstance(expected, dict):
        if not isinstance(echo_value, dict) or set(echo_value) != set(expected):
            return [path]
        return [p for k in sorted(expected) for p in departures(echo_value[k], expected[k], f"{path}/{k}")]
    if isinstance(expected, list):
        if not isinstance(echo_value, list) or len(echo_value) != len(expected):
            return [path]
        return [p for i, (x, y) in enumerate(zip(echo_value, expected, strict=True))
                for p in departures(x, y, f"{path}/{i}")]  # fmt: skip
    if isinstance(expected, int | float) and not isinstance(expected, bool):
        ok = isinstance(echo_value, int | float) and not isinstance(echo_value, bool)
        return [] if ok and _numbers_agree(float(echo_value), float(expected)) else [path]
    return [] if echo_value == expected else [path]


def router_echo(definition):
    """The router's part of the echo: collectors, events, inlets and links in the block's form. Without the router
    they are empty (a world with none, or a "no router" run)."""
    block = _operator(definition, ROUTER)
    if block is None:
        return dict(collectors=[], events=[], inlets_mM={}, links_pL_per_s=[])
    e = definition["experiment"]
    entries, flows, events = (e[key] for key in ROUTER_KEYS)
    sinks, inlets, collectors = set(block["sinks"]), list(block["inlets"]), set(block["collectors"])
    schedules = {}
    for entry in entries:
        schedules.setdefault(entry["inlet"], {})[entry["species"]] = entry["schedule"]
    echoed, buffers, refills = [], set(), set()
    for event in events:
        t, portions = event["time"], event["portions"]
        for p in portions:
            if p["to"] in sinks:  # A draw: the wash form pairs it with the refill of its node at its fraction.
                refill = [q for q in portions if q["to"] == p["from"] and q["from"] in inlets]
                if len(refill) != 1 or "fraction" not in p or refill[0].get("fraction") != p["fraction"]:
                    raise WorldError(f"a draw at {t} that is no wash-form exchange")
                inlet = refill[0]["from"]
                buffers.add(inlet)
                refills.add((t, inlet, p["from"]))
                echoed.append({"buffer_mM": {s: _value_at(sched, t) for s, sched in schedules[inlet].items()},
                               "fraction": p["fraction"], "kind": "exchange", "node": p["from"], "time_s": t})  # fmt: skip
        for p in portions:
            if p["to"] in sinks or (t, p["from"], p["to"]) in refills:
                continue
            if p["from"] in inlets and p["to"] in collectors and "volume_pL" in p:
                echoed.append({"inlet": p["from"], "kind": "delivery", "time_s": t, "to": p["to"],
                               "volume_pL": p["volume_pL"]})  # fmt: skip
            else:
                raise WorldError(f"a portion at {t} the block's events have no form for: {p['from']} -> {p['to']}")
    if buffers & {f["from"] for f in flows}:
        raise WorldError("an exchange's buffer inlet that also feeds a flow")
    return dict(
        collectors=list(block["collectors"]),
        events=echoed,
        inlets_mM={i: {s: [[x["time"], x["concentration_mM"]] for x in sched] for s, sched in schedules[i].items()}
                   for i in inlets if i not in buffers},  # fmt: skip
        links_pL_per_s=[[f["from"], f["to"], [[x["time"], x["rate_pL_per_s"]] for x in f["schedule"]]] for f in flows],
    )


def _value_at(schedule, t):
    """The value of a piecewise constant schedule in force at t."""
    value = None
    for x in schedule:
        if x["time"] <= t:
            value = x["concentration_mM"]
    if value is None:
        raise WorldError(f"a schedule with no value at {t}")
    return value
