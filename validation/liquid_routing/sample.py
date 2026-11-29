"""Liquid routing's format sample (TABLE.md §4): the builder's own table code run on invented worlds, with every
number replaced by a meaningless one of the same type, and a README listing every key and type to the leaf.

**What it covers** (§4): a completed run of each arm 1 to 7, a labelled run, a refused run of each kind, a stopped
run, a restart, a twin, a plant and the retry folder. Arm 6's kinds are run from the lift branch (amendment 5 V4).
The folders are `table/`, `table-retry/`, `table-arm6/` and `table-arm6-retry/`, each with its `records/` and
`SHA256SUMS`, and a meaningless sample of L1's map, `takeover_map_sample.json` (V5: before the judge's tag, the
layouts and a meaningless sample).

**The scrambling** (G22, the builder's reading): every JSON number of every table and record is replaced, an
integer by an integer and a float by a float, drawn from a seeded generator; booleans, nulls and strings are kept,
the digits inside strings included (messages, hashes, names: strings, from invented worlds). List lengths and keys
are kept. Then each `record_sha256` is the scrambled record's and `SHA256SUMS` the scrambled tables'. Nothing may be
taken from the sample but its keys, nesting and types (§4).

**The runs** (`sample_jobs`): the smokes' invented worlds (smoke.py; amendment 7, item 15), named in the registered
forms with `inv-` (G21), each a labelled development run through the registered driver and exporter. The labelled
kinds (a labelled run, and the labelled arm 7 pair) parse from lr-engine's c8; `--without-labels` leaves them out of a
dry run, and the sample the lead records holds them.

Usage (PYTHONPATH=src:., JAX_ENABLE_X64=1, JAX_PLATFORMS=cpu; the CPUs the lead allots, 22 and 23 from 28 November 2026):
  python -B -m validation.liquid_routing.sample build OUT --cpus 22,23 --lift-src LIFT/src [--without-labels]
OUT/format_sample/ is then the sample's root (amendment 7, item 9), to be copied to
validation/liquid_routing/format_sample/.
"""

import argparse
import copy
import hashlib
import json
import random
import sys
from pathlib import Path

SEED = 20261128


def scramble(value, rng):
    """`value` with every number replaced by a meaningless one of the same type (the module docstring)."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return rng.randint(-999, 999)
    if isinstance(value, float):
        return rng.uniform(-999.0, 999.0)
    if isinstance(value, dict):
        return {k: scramble(v, rng) for k, v in value.items()}
    if isinstance(value, list):
        return [scramble(v, rng) for v in value]
    raise TypeError(f"not JSON: {type(value).__name__}")


def _type(value):
    if isinstance(value, bool):
        return "boolean"
    if value is None:
        return "null"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    return "object" if isinstance(value, dict) else "list"


def leaves(value, path="", free=()):
    """{path: sorted types}: every key and type to the leaf. A list's items are `[]`; an object whose keys are
    names (runs, series, digests, species) is `{<name>}` where its path is in `free`."""
    out = {}

    def add(p, v):
        out.setdefault(p or "/", set()).add(_type(v))

    def walk(v, p):
        add(p, v)
        if isinstance(v, dict):
            for k, x in v.items():
                walk(x, f"{p}/{{<name>}}" if p in free else f"{p}/{k}")
        elif isinstance(v, list):
            for x in v:
                walk(x, f"{p}/[]")

    walk(value, path)
    return {p: sorted(t) for p, t in sorted(out.items())}


FREE = ("/runs", "/runs/{<name>}/series", "/runs/{<name>}/digests", "/runs/{<name>}/inputs/start_fmol",
        "/runs/{<name>}/inputs/start_fmol/{<name>}", "/runs/{<name>}/inputs/inlets_mM",
        "/runs/{<name>}/inputs/inlets_mM/{<name>}", "/runs/{<name>}/inputs/volumes_pL",
        "/runs/{<name>}/checks/diagnostics", "/runs/{<name>}/events/[]/before", "/runs/{<name>}/events/[]/sample",
        "/runs/{<name>}/events/[]/supplied", "/runs/{<name>}/events/[]/amount")  # fmt: skip


def readme(folders):
    """The README's listing: each table file's keys and types to the leaf (`definition` and `checks` beyond their
    own key are recorded, not part of the contract's leaves)."""
    lines = []
    for folder in folders:
        for path in sorted(Path(folder).glob("table_arm*.json")):
            doc = json.loads(path.read_text())
            lines.append(f"### `{Path(folder).name}/{path.name}`\n")
            lines.append("| Path | Types |\n| --- | --- |")
            for p, types in leaves(doc, free=FREE).items():
                if "/definition/" in p:
                    continue
                lines.append(f"| `{p}` | {', '.join(types)} |")
            lines.append("")
    return "\n".join(lines)


def scramble_folder(folder, seed=SEED):
    """Scramble a table folder in place: records first, then each entry's `record_sha256`, then the tables, then
    `SHA256SUMS` (the module docstring)."""
    folder = Path(folder)
    rng = random.Random(seed)
    shas = {}
    for path in sorted((folder / "records").glob("*.json")):
        text = json.dumps(scramble(json.loads(path.read_text()), rng), indent=1, sort_keys=True) + "\n"
        path.write_text(text)
        shas[f"records/{path.name}"] = hashlib.sha256(text.encode()).hexdigest()
    for path in sorted(folder.glob("table_arm*.json")):
        doc = scramble(json.loads(path.read_text()), rng)
        for entry in doc["runs"].values():
            entry["record_sha256"] = shas[entry["record"]]
        path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(folder.glob("table_arm*.json"))]
    (folder / "SHA256SUMS").write_text("".join(lines))


# ------------------------------------------------------------------ the runs


FOLDERS = ("table", "table-retry", "table-arm6", "table-arm6-retry")


def sample_jobs(*, labels=True):
    """{folder: [jobs]}: the sample's runs (the module docstring), each kind TABLE §4 names."""
    from validation.liquid_routing import jobs, smoke, takeover

    def one(name, arm, world, block, step, heat, **kw):
        return jobs.job(name, arm, world=world, block=block, step_s=step, heat=heat, **kw)

    stop = dict(kind="check", status="refused")
    mid, tr = smoke.two_wells(smoke.LEVELS["mid"], smoke.PA_ARM1), smoke.two_wells(smoke.LEVELS["tr"], smoke.PA_ARM1)
    exchange = next(j["block"] for j in smoke.arm2_router_jobs() if j["world"] == "smoke-N-buffered")
    none = smoke.two_wells((2.6, 0.65), smoke.PA_ARM2, end=104.0, outputs="every step")
    chain = smoke._chain(("A", "B"), smoke.CHAIN_V, smoke.CHAIN_Q, end=56.0)
    ring = next(j["block"] for j in smoke.arm3_jobs() if j["world"] == "smoke-ring")
    unbalanced = copy.deepcopy(chain)
    unbalanced["links_pL_per_s"][1][2] = [[0.0, 0.3]]  # A gives 0.3 where it takes 0.225: a definition refusal.
    sites = next(j["block"] for j in smoke.arm3_jobs() if j["world"] == "smoke-sites")
    deliveries = next(j["block"] for j in smoke.arm4_jobs() if j["world"] == "smoke-G-forward")
    flow = next(j["block"] for j in smoke.arm4_jobs() if j["world"] == "smoke-G-flow")
    heats = next(j["block"] for j in smoke.arm5_jobs() if j["world"] == "smoke-H-levels")
    faced = next(j["block"] for j in smoke.arm6_jobs() if j["world"] == "smoke-J-flow")
    off = next(j["block"] for j in smoke.arm6_jobs() if j["world"] == "smoke-J-off")
    table = [
        one("inv-eq-mid exact j=0", 1, "inv-eq-mid", mid, 0.5, "exact"),
        one("inv-eq-mid default j=0", 1, "inv-eq-mid", mid, 0.125, "default"),
        one("inv-eq-tr default recorded", 1, "inv-eq-tr", tr, 0.125, "default", role="recorded"),
        one("inv-N-buffered exact j=0", 2, "inv-N-buffered", exchange, 1.0, "exact"),
        one("inv-N-none exact j=0", 2, "inv-N-none", none, 1.0, "exact"),
        one("inv-eq-tr default stop", 2, "inv-eq-tr", tr, 0.4, "default", role="expected stop", expects=stop),
        one("inv-P8 event", 2, "inv-N-buffered", exchange, 0.25, "exact", variant="event heat not booked",
            role="plant", expects=stop),
        one("inv-F1 h=1.0", 3, "inv-F1", chain, 1.0, "exact"),
        one("inv-F6 h=4.0 refused", 3, "inv-F6", ring, 4.0, "exact", role="expected refusal",
            expects=dict(kind="domain", status="refused")),
        one("inv-F5 h=1.0", 3, "inv-F5", unbalanced, 1.0, "exact"),
        one("inv-F2 h=1.0", 3, "inv-F2", chain, 1.0, "exact", time_limit_step=3),
        one("inv-F7 h=1.0", 3, "inv-F7", sites, 1.0, "exact"),
        one("inv-F7 h=1.0 no router", 3, "inv-F7", sites, 1.0, "exact", variant="no router", role="support"),
        one("inv-P8 flow", 3, "inv-F1", chain, 1.0, "exact", variant="flow heat not booked", role="plant",
            expects=stop),
        one("inv-G1 h=1.0", 4, "inv-G1", deliveries, 1.0, "exact"),
        one("inv-G5 h=1.0", 4, "inv-G5", flow, 1.0, "exact"),
        one("inv-G5 h=1.0 restart", 4, "inv-G5", flow, 1.0, "exact", variant="restart at 52.0 s", role="support"),
        one("inv-H1 h=0.25", 5, "inv-H1", heats, 0.25, "exact"),
    ]  # fmt: skip
    if labels:
        labelled = copy.deepcopy(chain)
        labelled["labels"] = {"base": "plain", "names": ["plain", "tag"], "species": "T", "start_shares": {"A": {"tag": 1.0}}}
        table.append(one("inv-F1L h=1.0", 3, "inv-F1L", labelled, 1.0, "exact"))
    # The sample's own pair, none of the six and not the rehearsal's (whose arrays the judge must not hold before the
    # rehearsal: the sample keeps strings, the records' base64 arrays among them).
    pair = SAMPLE_PAIR if labels else f"{SAMPLE_PAIR}, unlabelled"
    wash = sample_pair() if labels else _unlabelled(sample_pair())
    records = takeover.pair_map(takeover.REHEARSAL_PAIR if labels else "unlabelled", wash)["records"]
    for side, definition in (("wash", wash), ("router", takeover.router_side(wash))):
        table.append(jobs.job(f"{pair} {side}", 7, world=pair, definition=definition,
                              pair=dict(name=pair, side=side, records=records)))  # fmt: skip
    return {
        "table": table,
        "table-retry": [one("inv-eq-mid exact j=4 retry", 1, "inv-eq-mid", mid, 0.125, "exact"),
                        one("inv-N-buffered exact j=3 retry", 2, "inv-N-buffered", exchange, 0.125, "exact"),
                        one("inv-H1 h=0.03125 retry", 5, "inv-H1", heats, 0.03125, "exact")],
        "table-arm6": [one("inv-J1 h=0.5", 6, "inv-J1", faced, 0.5, "exact"),
                       one("inv-J0 h=0.25", 6, "inv-J0", off, 0.25, "exact"),
                       one("inv-J0 h=0.25 no router", 6, "inv-J0", off, 0.25, "exact", variant="no router",
                           role="support")],
        "table-arm6-retry": [one("inv-J1 h=0.0625 retry", 6, "inv-J1", faced, 0.0625, "exact")],
    }  # fmt: skip


SAMPLE_PAIR = "inv-sample wash"


def sample_pair():
    """The format sample's arm 7 pair: the rehearsal pair's fixture form with washes of its own (other fractions,
    times and buffer), so that its arrays are not the rehearsal pair's."""
    from validation.liquid_routing import takeover

    out = copy.deepcopy(takeover.wash_definitions()[takeover.REHEARSAL_PAIR])
    out["experiment"][takeover.WASH_EVENTS] = [
        dict(time=0.002, node="P", fraction=0.45, buffer_mM={"S": 3.5e-4}),
        dict(time=0.005, node="Q", fraction=0.8, buffer_mM={"S": 3.5e-4}),
        dict(time=0.007, node="P", fraction=1.0, buffer_mM={"S": 3.5e-4}),
    ]
    return out


def _unlabelled(definition):
    out = copy.deepcopy(definition)
    out["model"]["operators"] = [op for op in out["model"]["operators"]
                                 if op["law"] != "cells.operator.neutral_arrival_labels@1"]  # fmt: skip
    out["experiment"].pop("label_arrivals", None)
    return out


def build(out, cpus, *, lift_src, labels=True):
    """Run the sample's jobs (arm 6's from `lift_src`), export each folder's tables, scramble them, and write the L1
    sample and the README: OUT/format_sample/."""
    from validation.liquid_routing import exporter, jobs, takeover

    out = Path(out)
    root = out / "format_sample"
    for folder, items in sample_jobs(labels=labels).items():
        stage = out / f"stage-{folder}"
        jobs.write_jobs(items, stage)
        jobs.run_jobs(stage, cpus, src=lift_src if "arm6" in folder else None)
        tables = {}
        for item in items:
            tables.setdefault(item["arm"], []).append(item["run"])
        exporter.export(stage / "records", root / folder, tables)
        scramble_folder(root / folder)
    sample_map = takeover.pair_map("inv-sample pair", _unlabelled(sample_pair()))
    (root / "takeover_map_sample.json").write_text(json.dumps(
        dict(kind=takeover.MAP_KIND, pairs={"inv-sample pair": sample_map}), indent=1, sort_keys=True) + "\n")
    (root / "README.md").write_text(README_HEAD + readme([root / f for f in FOLDERS]) + "\n")
    return root


README_HEAD = """# Liquid routing's format sample (TABLE.md §4)

The builder's table code (validation/liquid_routing/: worlds, driver, exporter) run on invented worlds
(amendment 7, item 15), with every JSON number of every table and record replaced by a meaningless one of its type
(G22): nothing may be taken from it but its keys, nesting and types (TABLE §4). Made by
`python -B -m validation.liquid_routing.sample build`.

| Folder | What it holds |
| --- | --- |
| `table/` | Arms 1 to 5 and 7: completed runs of each, a labelled run (`inv-F1L h=1.0`), a refusal of each kind (`inv-F6 h=4.0 refused`, domain at parse; `inv-F5 h=1.0`, definition; `inv-F2 h=1.0`, harness by the driver's time limit; the stops, check), stops (`inv-eq-tr default stop`, and the plants `inv-P8 event` and `inv-P8 flow` with `host_patch`), a restart (`inv-G5 h=1.0 restart`), twins (`inv-N-none exact j=0`; `inv-F7 h=1.0 no router`), a recorded run, and arm 7's pair (`<pair> wash`, `<pair> router`, with `digests`) |
| `table-retry/` | Retry runs of arms 1, 2 and 5 |
| `table-arm6/` | Arm 6, run from the lift branch (its `engine_revision` the lift's), with a twin |
| `table-arm6-retry/` | Arm 6's retry run |
| `takeover_map_sample.json` | A meaningless sample of L1's map (amendment 5) |

Each folder holds `table_arm<k>.json`, `SHA256SUMS` (the tables) and `records/<run>.json` (each `record`, bound by
`record_sha256`). Below: every key and type to the leaf, per table file. An object whose keys are names (runs,
series, digests, species, inlets, nodes, diagnostics, an event's species) is written `{<name>}`, a list's items `[]`;
`definition` is the engine's declaration as run, recorded, and its leaves are not listed.

"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("build")
    one.add_argument("out")
    one.add_argument("--cpus", required=True)
    one.add_argument("--lift-src", required=True)
    one.add_argument("--without-labels", action="store_true")
    args = parser.parse_args(argv)
    root = build(args.out, [int(c) for c in args.cpus.split(",")], lift_src=args.lift_src, labels=not args.without_labels)
    print(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
