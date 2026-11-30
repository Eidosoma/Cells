"""Arm 7, the takeover (CRITERIA.md §3.8; amendment 4 item 1; amendment 5 V5 and L1): the pairs' wash-side
definitions from their fixtures, the router side of each, L1's canonical form, and the digests of saved arrays.

**The pairs.** SPEC §6 names the six; amendment 5 (D) names their fixtures. The calls are the builder's readings,
which the lead confirmed on 28 November 2026 as the working choice:
- "review well": the compiled row of tests/unit/test_wash_schedule_runs.py, FR-27's review well
  (validation/tissue/wash_schedule_fixtures.well, every default) washed by half at 0.02 s with buffer at the
  tracer's trace, dt 0.01 s to 0.05 s. The spec fixes its event nowhere; amendment 7 is to (the lead, Q2);
- "labelled twins True" and "labelled twins False": FR-44's twins,
  tests/unit/test_neutral_labels_events.washed_world(labelled=True | False, made=True), its five WASHES;
- "draw unmixed", "draw mixed" and "draw port": FR-37's draws, validation/sampling/uneven_draw.world(case).
The rehearsal's pair (REHEARSAL_PAIR) is the builder's own: a wash fixture that is none of the six (V5), on the
fixtures' quiescent world.

`takeover_pairs.json` is `{"<pair>": <definition>}` (V5): each pair's wash-side declaration, made here from the
fixtures (`python -B -m validation.liquid_routing.takeover pairs OUT`), JSON-normal (as json.loads returns it), so
the definition a run is given is the file's object itself, and its router side is `router_side` of that object.

**The digest** of a saved array (TABLE §3 `digests`; the builder's reading, G14): the sha256 of its header, the
canonical JSON of {"dtype": numpy's dtype.str, "shape": [...]} (sorted keys, separators "," and ":"), then one
newline, then its bytes in C order. A mapped meaning's part is the router array selected by the map's `index`, one
item per axis, an integer selecting there and null keeping (L1), with no cast: its digest is taken as it is.
"""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REGISTERED_PAIRS = ("review well", "labelled twins True", "labelled twins False", "draw unmixed", "draw mixed",
                    "draw port")  # fmt: skip
# The meanings of the map (V5, L1), each (wash array, router array), compared bit for bit with `index` null (the same
# axes and float64 on both sides, builder A's A3). The eight V5 requires; label_removals in the labelled pairs (V5 asks
# it of "labelled twins True"; the strict fill compares it in every labelled pair, G29); and the meanings the builder
# adds (V5, L89): the wash's ion-ledger error (amendment 7, item 14: an array of a ledger's error is an amount, so it
# is mapped, never in wash_only; A-FORMS' Changes 1), and the observer's copy of each record (G24, the strict fill: the
# reading note of 28 November), the magnitude's among them.
REQUIRED = {
    "latest_sample": ("wash_last_sample_fmol", "routing_last_removed_fmol"),
    "latest_supply": ("wash_last_supply_fmol", "routing_last_supplied_fmol"),
    "latest_heat": ("wash_last_mixing_heat_pJ", "routing_last_mixing_heat_pJ"),
    "cumulative_sample": ("wash_collected_fmol", "routing_removed_fmol"),
    "cumulative_supply": ("wash_supplied_fmol", "routing_supplied_fmol"),
    "cumulative_heat": ("wash_mixing_heat_pJ", "routing_mixing_heat_pJ"),
    "cumulative_sample_free_energy": ("wash_sample_free_energy_pJ", "routing_removed_free_energy_pJ"),
    "cumulative_buffer_free_energy": ("wash_buffer_free_energy_pJ", "routing_supplied_free_energy_pJ"),
}
WASH_MEANINGS = {meaning: wash for meaning, (wash, _) in REQUIRED.items()}
LABEL_REMOVALS = "label_outside_removed_fmol"
MAGNITUDE = ("wash_energy_magnitude_pJ", "routing_energy_magnitude_pJ")
ADDED = {
    "ion_ledger_error": ("ledger:wash_ions", "ledger:routing_ions"),
    "ion_ledger_error_max": ("diagnostic:max_wash_ions_error_fmol", "diagnostic:max_routing_ions_error_fmol"),
    **{f"observed_{meaning}": (f"observed_{wash}", f"observed_{router}") for meaning, (wash, router) in REQUIRED.items()},
    "observed_magnitude": (f"observed_{MAGNITUDE[0]}", f"observed_{MAGNITUDE[1]}"),
}
# The wash's arrays that no router array maps, with V5's marks: true for the one record that keeps a magnitude of the
# wash's energy bookings (the lead's ruling: V5 and L1's form, its mark alone true), false for the rest.
WASH_ONLY = {
    MAGNITUDE[0]: ("the magnitudes of the wash's energy bookings at each node: a rounding scale of its ledger terms, "
                   "not physics (V5's disclosed exception); the router's, routing_energy_magnitude_pJ, holds the same "
                   "expression and stands in router_only", True),
    "wash_applied": ("the count of the events applied at each node (int64), the wash's own event counter; the router "
                     "counts its one event list, routing_events_applied", False),
    "observed_wash_applied": ("the observer's copy of the wash's event count", False),
    "wash_node": ("the wash's layout: the outside nodes it washes", False),
    "wash_ion": ("the wash's layout: the charged species, whose buffer is the node's own composition", False),
}
# The router's own arrays that no wash array maps, with their reasons: each state field (and the observer's copy of
# it), each layout field, and its own two other ledgers and their diagnostics (builder A's A2, A3 and A5).
ROUTER_STATE_REASONS = {
    "routing_carried_out_fmol": "node-to-node liquid out of each node, which a re-declared wash never moves (zero)",
    "routing_carried_in_fmol": "node-to-node liquid into each node, which a re-declared wash never moves (zero)",
    "routing_energy_magnitude_pJ": "the magnitudes of the router's energy bookings at each node, a rounding scale; "
                                   "the wash's, its same expression, stands in wash_only with V5's one true mark",
    "routing_events_applied": "the count of the router's events applied (int64), one counter for its event list",
    "routing_sink_fmol": "the router's totals per sink; the wash keeps its samples per node, which "
                         "cumulative_sample maps",
    "routing_sink_volume_pL": "the volume each sink took; the wash records no volume",
    "routing_sink_free_energy_pJ": "F of what each sink took, per sink; the wash's per node is "
                                   "cumulative_sample_free_energy",
    "routing_inlet_supplied_fmol": "the router's totals per inlet; the wash's buffer supply per node is "
                                   "cumulative_supply",
    "routing_inlet_volume_pL": "the volume each inlet supplied; the wash records no volume",
    "routing_inlet_free_energy_pJ": "F of what each inlet supplied, per inlet; the wash's per node is "
                                    "cumulative_buffer_free_energy",
    **{f"routing_collector_{name}": "a collector's record; a re-declared wash has no collector (zero-size)"
       for name in ("fmol", "volume_pL", "free_energy_pJ", "mixing_heat_pJ", "delivered_free_energy_pJ",
                    "energy_magnitude_pJ", "last_fmol", "last_volume_pL", "last_loss_pJ", "last_resident_pJ",
                    "last_arriving_pJ")},
}  # fmt: skip
ROUTER_LAYOUT_REASON = "the router's layout (its plan of routed nodes, segments, events and Q7's check), which the wash has none of"
ROUTER_LEDGER_REASONS = {
    "ledger:routing_material": "the router's own material ledger of its books, records and inlets (A5), which the wash "
                               "has no counterpart of",
    "ledger:routing_volume": "the router's own volume ledger of its records and inlets (A5)",
    "diagnostic:max_routing_material_error_fmol": "the largest error of the router's own material ledger over the run",
    "diagnostic:max_routing_volume_error_pL": "the largest error of the router's own volume ledger over the run",
}  # fmt: skip
REHEARSAL_PAIR = "inv-two-node wash"
WASH = "cells.operator.scheduled_compartment_wash@1"
ROUTER = "cells.operator.liquid_routing@1"
WASH_EVENTS = "compartment_wash_events"
HERE = Path(__file__).resolve().parent


# ------------------------------------------------------------------ the wash sides


def _review_well():
    from validation.tissue import wash_schedule_fixtures as wfx

    return wfx.with_wash(wfx.well(dt=0.01, end=0.05, observation_times=[0.0, 0.02, 0.05]), ["well"],
                         [(0.02, "well", 0.5, {wfx.TRACER: wfx.TRACE_mM})])  # fmt: skip


def _twins(labelled):
    from tests.unit.test_neutral_labels_events import washed_world

    return washed_world(labelled=labelled, made=True)


def _draw(case):
    from validation.sampling import uneven_draw

    return uneven_draw.world(case)


def _two_node_wash():
    """The rehearsal's pair (none of the six): two finite nodes of 40 and 25 pL facing a probe cell through
    patches nothing crosses, S at 0.3 and 0.05 mM, labelled base and cohort (0.4 and 0.6 at P, all base at Q), and
    four washes: P by 0.6 at 0.003 s, Q whole at 0.004 s, P by 0.25 at 0.006 s and Q by 0.125 at 0.006 s, each
    with buffer at S 2e-4 mM; dt 1e-3 s to 8e-3 s, every step observed."""
    from validation.tissue import secreted_species_fixtures as fx
    from validation.tissue import wash_schedule_fixtures as wfx

    dt, end = 1e-3, 8e-3
    raw = fx.world(
        cells=(("probe", 1.0),),
        nodes=(("P", 40.0), ("Q", 25.0)),
        baths=("bath",),
        contacts=(("port_P", "probe", "P"), ("port_Q", "probe", "Q")),
        faces=(),
        dt=dt,
        end=end,
        observation_times=[round(k * dt, 10) for k in range(9)],
        trace_mM=1e-12,
        concentrations_mM={"P": 0.3, "Q": 0.05},
    )
    buffer = {fx.SPECIES: 2e-4}
    events = [(0.003, "P", 0.6, buffer), (0.004, "Q", 1.0, buffer), (0.006, "P", 0.25, buffer),
              (0.006, "Q", 0.125, buffer)]  # fmt: skip
    raw = wfx.with_wash(raw, ["P", "Q"], events)
    raw["model"]["operators"].append(dict(law="cells.operator.neutral_arrival_labels@1", species=[dict(
        id=fx.SPECIES, labels=["base", "cohort"], initial=[dict(node="P", shares={"base": 0.4, "cohort": 0.6})])]))  # fmt: skip
    raw["experiment"]["label_arrivals"] = []  # Every arrival joins the base: no window opens.
    return raw


PAIRS = {
    "review well": _review_well,
    "labelled twins True": lambda: _twins(True),
    "labelled twins False": lambda: _twins(False),
    "draw unmixed": lambda: _draw("unmixed"),
    "draw mixed": lambda: _draw("mixed"),
    "draw port": lambda: _draw("port"),
    REHEARSAL_PAIR: _two_node_wash,
}


def wash_definitions():
    """{pair: its wash-side definition}, JSON-normal, every pair of PAIRS."""
    return {name: json.loads(json.dumps(make(), allow_nan=False)) for name, make in PAIRS.items()}


def wash_index(definition):
    """The wash's position in the composite's operators."""
    found = [i for i, op in enumerate(definition["model"]["operators"]) if op.get("law") == WASH]
    if len(found) != 1:
        raise ValueError("a pair's wash side declares the wash once")
    return found[0]


def wash_paths(definition):
    """The wash side's `definition_paths` (L1): its operator entry and its events."""
    return [f"/model/operators/{wash_index(definition)}", f"/experiment/{WASH_EVENTS}"]


ROUTER_KEYS = ("liquid_routing_inlets", "liquid_routing_flows", "liquid_routing_events")
SINK, BUFFER = "sample", "buffer"


def router_side(definition):
    """The router side of a pair (builder A's A3, A-FORMS-2026-11-28.md): the wash side with the wash's entry
    replaced, at its index, by the router's, and its events by the router's three schedules. Each wash (t, n, f,
    buffer) becomes the portions {n -> sample, fraction f} and {buffer -> n, fraction f} of the router's event at
    t; washes at one instant are one event, in declared order; one sink; one inlet per distinct buffer composition
    (buffer, buffer_1, ...), holding it from t = 0 for every neutral species the buffer names; no flow. The wash's
    nodes and ions are the router's."""
    out = copy.deepcopy(definition)
    k = wash_index(out)
    wash = out["model"]["operators"][k]
    washes = out["experiment"].pop(WASH_EVENTS)
    species = list(washes[0]["buffer_mM"]) if washes else []
    inlets, links, timed = {}, [], {}
    for event in washes:
        composition = tuple((s, event["buffer_mM"][s]) for s in species)
        if [s for s, _ in composition] != list(event["buffer_mM"]):
            raise ValueError("every wash's buffer names the same species, in one order")
        if composition not in inlets:
            inlets[composition] = BUFFER if not inlets else f"{BUFFER}_{len(inlets)}"
        inlet, node, f = inlets[composition], event["node"], event["fraction"]
        for link in ({"from": node, "to": SINK}, {"from": inlet, "to": node}):
            if link not in links:
                links.append(link)
        timed.setdefault(event["time"], []).extend(
            [{"from": node, "to": SINK, "fraction": f}, {"from": inlet, "to": node, "fraction": f}])
    out["model"]["operators"][k] = dict(law=ROUTER, nodes=list(wash["nodes"]), inlets=list(inlets.values()),
                                        sinks=[SINK], collectors=[], links=links, ions=wash["ions"])  # fmt: skip
    entries = [{"inlet": inlet, "species": s, "schedule": [{"time": 0.0, "concentration_mM": c}]}
               for composition, inlet in inlets.items() for s, c in composition]  # fmt: skip
    events = [{"time": t, "portions": portions} for t, portions in sorted(timed.items())]
    out["experiment"].update(dict(zip(ROUTER_KEYS, (entries, [], events), strict=True)))
    return out


def router_index(definition):
    found = [i for i, op in enumerate(definition["model"]["operators"]) if op.get("law") == ROUTER]
    if len(found) != 1:
        raise ValueError("a pair's router side declares the router once")
    return found[0]


def router_paths(definition):
    """The router side's `definition_paths` (L1): its operator entry and its three schedules."""
    return [f"/model/operators/{router_index(definition)}", *(f"/experiment/{key}" for key in ROUTER_KEYS)]


# ------------------------------------------------------------------ L1's canonical form


def _normal(value):
    """L1: every number that is not a boolean as repr(float(x)); NaN refused."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int | float):
        x = float(value)
        if x != x or x in (float("inf"), float("-inf")):
            raise ValueError("L1's canonical form holds no NaN or infinity")
        return _Float(x)
    if isinstance(value, dict):
        return {k: _normal(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_normal(v) for v in value]
    raise TypeError(f"not JSON: {type(value).__name__}")


class _Float(float):
    def __repr__(self):
        return repr(float(self))


def canonical(value):
    """L1's canonical bytes: keys sorted, separators "," and ":", UTF-8 with non-ASCII unescaped, every number
    that is not a boolean written as repr(float(x))."""
    def encode(v):
        if isinstance(v, _Float):
            return repr(float(v))
        if isinstance(v, dict):
            return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + encode(v[k]) for k in sorted(v)) + "}"
        if isinstance(v, list):
            return "[" + ",".join(encode(x) for x in v) + "]"
        return json.dumps(v, ensure_ascii=False)

    return encode(_normal(value)).encode("utf-8")


def canonical_sha256(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _tokens(pointer):
    if not pointer.startswith("/"):
        raise ValueError(f"a JSON pointer starts with '/': {pointer!r}")
    return [t.replace("~1", "/").replace("~0", "~") for t in pointer[1:].split("/")]


def resolve(document, pointer):
    node = document
    for token in _tokens(pointer):
        node = node[int(token)] if isinstance(node, list) else node[token]
    return node


def remove_paths(document, pointers):
    """A copy of `document` with each pointer's subtree removed (L1): every pointer resolved against the whole
    object first, then removed deepest and highest index first. An empty pointer, or one that does not resolve,
    is refused."""
    out = copy.deepcopy(document)
    parsed = []
    for pointer in pointers:
        if pointer in ("", "/"):
            raise ValueError("a definition path is never the whole document")
        resolve(out, pointer)  # Raises where it does not resolve.
        parsed.append(_tokens(pointer))

    def order(tokens):
        last = tokens[-1]
        return (-len(tokens), -(int(last) if last.isdigit() else -1), tokens)

    for tokens in sorted(parsed, key=order):
        parent = out
        for token in tokens[:-1]:
            parent = parent[int(token)] if isinstance(parent, list) else parent[token]
        if isinstance(parent, list):
            del parent[int(tokens[-1])]
        else:
            del parent[tokens[-1]]
    return out


# ------------------------------------------------------------------ digests


def digest(array):
    """The builder's digest of a saved array (the module docstring)."""
    array = np.asarray(array)
    if array.dtype.hasobject:
        raise TypeError("an object array has no digest of its bytes")
    header = json.dumps({"dtype": array.dtype.str, "shape": list(array.shape)}, sort_keys=True,
                        separators=(",", ":")).encode()  # fmt: skip
    return hashlib.sha256(header + b"\n" + np.ascontiguousarray(array).tobytes()).hexdigest()


def select(array, index):
    """L1's `index`: one item per axis of the array, an integer selecting there and null keeping; null keeps the
    whole."""
    array = np.asarray(array)
    if index is None:
        return array
    if len(index) != array.ndim:
        raise ValueError(f"an index has one item per axis: {len(index)} for {array.ndim}")
    return array[tuple(slice(None) if i is None else int(i) for i in index)]


# ------------------------------------------------------------------ the map


MAP_KIND = "liquid-routing takeover map, version 2"
LABELLED = ("labelled twins True", REHEARSAL_PAIR)  # The pairs whose worlds hold labels (V5: the first is required).


def router_only():
    """{array: reason} of every array the router side alone saves, from the engine's own declarations
    (cells.operators.liquid_routing: STATE_AXES with the observer's copy of each, LAYOUT_FIELDS, LEDGERS,
    LEDGER_DIAGNOSTICS), less the mapped ones."""
    from cells.operators import liquid_routing as lr

    mapped = {r for _, r in REQUIRED.values()} | {r for _, r in ADDED.values()}
    out = {}
    for field in lr.STATE_AXES:
        if field in mapped:
            continue
        reason = ROUTER_STATE_REASONS[field]
        out[field] = reason
        if f"observed_{field}" not in mapped:
            out[f"observed_{field}"] = f"the observer's copy of {field}: {reason}"
    for field in lr.LAYOUT_FIELDS:
        out[field] = ROUTER_LAYOUT_REASON
    for name, reason in ROUTER_LEDGER_REASONS.items():
        out[name] = reason
    return out


def pair_map(pair, definition):
    """One pair's entry of L1's map: its side-specific pointers, its meanings, no both_differ (the development pair
    shows none needed), and its one-sided arrays with their reasons and V5's marks."""
    records = {m: dict(wash=w, router=r, index=None) for m, (w, r) in {**REQUIRED, **ADDED}.items()}
    if pair in LABELLED:
        records["label_removals"] = dict(wash=LABEL_REMOVALS, router=LABEL_REMOVALS, index=None)
    return dict(
        definition_paths=dict(wash=wash_paths(definition), router=router_paths(router_side(definition))),
        records=records,
        both_differ={},
        wash_only={name: dict(reason=reason, record=mark) for name, (reason, mark) in WASH_ONLY.items()},
        router_only=router_only(),
    )


def verify(entry, wash_digests, router_digests):
    """The faults of one pair's map against its two runs' digests (L1, V5; the builder's own check, written from
    the text): every one-sided array mapped or listed, every listed array saved, every meaning's mapped digests
    present and equal, every same-name array equal or in both_differ, and at most one true mark."""
    faults = []
    w, r = set(wash_digests), set(router_digests)
    mapped_w = {m["wash"] for m in entry["records"].values()}
    mapped_r = {m["router"] for m in entry["records"].values()}
    for name in sorted(w - r - {n for n in w if n.startswith("mapped:")}):
        if name not in mapped_w and name not in entry["wash_only"]:
            faults.append(f"wash array {name} is neither mapped nor in wash_only")
    for name in sorted(r - w - {n for n in r if n.startswith("mapped:")}):
        if name not in mapped_r and name not in entry["router_only"]:
            faults.append(f"router array {name} is neither mapped nor in router_only")
    for name in entry["wash_only"]:
        if name not in w:
            faults.append(f"wash_only names {name}, which the wash side does not save")
    for name in entry["router_only"]:
        if name not in r:
            faults.append(f"router_only names {name}, which the router side does not save")
    for meaning in entry["records"]:
        key = f"mapped:{meaning}"
        if key not in wash_digests or key not in router_digests:
            faults.append(f"{key} is absent from a side's digests")
        elif wash_digests[key] != router_digests[key]:
            faults.append(f"{key} differs")
    for name in sorted((w & r) - {n for n in w if n.startswith("mapped:")}):
        if wash_digests[name] != router_digests[name] and name not in entry["both_differ"]:
            faults.append(f"{name} differs between the sides")
    if sum(1 for v in entry["wash_only"].values() if v["record"]) > 1:
        faults.append("more than one wash_only entry is marked true")
    return faults


def saved_names(parse):
    """The names a side's run saves (G14), predicted from its parse-only record with no step: its state fields, its
    layout, `ledger:<name>` and `diagnostic:<key>`. The observer's copies are added by `static_check`."""
    return (set(parse["fields"]) | set(parse["layout"]) | {f"ledger:{n}" for n in parse["ledgers"]}
            | {f"diagnostic:{k}" for k in parse["diagnostics"]})  # fmt: skip


def static_check(entry, wash_parse, router_parse):
    """The faults of one pair's map against its two sides' parse-only records, with no step: every array one side
    alone saves (and the observer's copy of each such state field) mapped or listed, and every array the map names
    saved on its side."""
    w, r = saved_names(wash_parse), saved_names(router_parse)
    own_w, own_r = w - r, r - w
    own_w |= {f"observed_{f}" for f in own_w & set(wash_parse["fields"])}
    own_r |= {f"observed_{f}" for f in own_r & set(router_parse["fields"])}
    w |= own_w
    r |= own_r
    listed_w = {m["wash"] for m in entry["records"].values()} | set(entry["wash_only"])
    listed_r = {m["router"] for m in entry["records"].values()} | set(entry["router_only"])
    faults = [f"wash array {n} is neither mapped nor listed" for n in sorted(own_w - listed_w)]
    faults += [f"router array {n} is neither mapped nor listed" for n in sorted(own_r - listed_r)]
    faults += [f"the map names {n}, which the wash side does not save" for n in sorted(listed_w - w)]
    faults += [f"the map names {n}, which the router side does not save" for n in sorted(listed_r - r)]
    return faults


def write_map(path, pairs, names):
    doc = dict(kind=MAP_KIND, pairs={name: pair_map(name, pairs[name]) for name in names})
    Path(path).write_text(json.dumps(doc, indent=1, sort_keys=True, allow_nan=False) + "\n")
    return doc


# ------------------------------------------------------------------ the file


def write_pairs(path):
    pairs = wash_definitions()
    Path(path).write_text(json.dumps(pairs, indent=1, sort_keys=True, allow_nan=False) + "\n")
    return pairs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("pairs", help="write takeover_pairs.json from the fixtures")
    one.add_argument("out")
    two = sub.add_parser("check", help="regenerate the pairs and compare them with a file, by value")
    two.add_argument("file")
    three = sub.add_parser("map", help="write L1's map for the six pairs, or the rehearsal's for its own pair")
    three.add_argument("pairs")
    three.add_argument("out")
    three.add_argument("--rehearsal", action="store_true")
    four = sub.add_parser("static", help="check a map against the gate's parse records of each pair's two sides")
    four.add_argument("map")
    four.add_argument("parsed", help="the gate's OUT/parsed folder")
    five = sub.add_parser("regenerate", help="regenerate a map and compare it with the filed one")
    five.add_argument("pairs")
    five.add_argument("map")
    five.add_argument("--rehearsal", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "static":
        doc = json.loads(Path(args.map).read_text())
        bad = 0
        for name, entry in doc["pairs"].items():
            paths = [Path(args.parsed) / f"{name} {side}.json" for side in ("wash", "router")]
            if not all(p.exists() for p in paths):
                print(f"{name}: no parse record of both sides")
                continue
            parses = [json.loads(p.read_text()) for p in paths]
            if any(p["status"] != "parsed" for p in parses):
                print(f"{name}: a side did not parse ({[p['status'] for p in parses]})")
                continue
            faults = static_check(entry, *parses)
            bad += len(faults)
            print(f"{name}: " + ("consistent" if not faults else "; ".join(faults)))
        return 1 if bad else 0
    if args.command == "regenerate":
        pairs = json.loads(Path(args.pairs).read_text())
        names = [REHEARSAL_PAIR] if args.rehearsal else list(REGISTERED_PAIRS)
        made = dict(kind=MAP_KIND, pairs={name: pair_map(name, pairs[name]) for name in names})
        same = made == json.loads(Path(args.map).read_text())
        print("equal" if same else "differs")
        return 0 if same else 1
    if args.command == "map":
        pairs = json.loads(Path(args.pairs).read_text())
        write_map(args.out, pairs, [REHEARSAL_PAIR] if args.rehearsal else list(REGISTERED_PAIRS))
        return 0
    if args.command == "pairs":
        pairs = write_pairs(args.out)
        for name, definition in pairs.items():
            print(f"{name}: {canonical_sha256(definition)}")
        return 0
    filed = json.loads(Path(args.file).read_text())
    made = wash_definitions()
    same = filed == made
    print("equal" if same else f"differ: {sorted(k for k in made if filed.get(k) != made[k])}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
