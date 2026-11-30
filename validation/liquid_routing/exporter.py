"""Liquid routing's exporter: the engine table (validation/liquid_routing/spec/TABLE.md §1 to §3) from the driver's
run records alone.

It forms no value (TABLE §1: nothing that needs a second run). Each run's entry is its record's `entry`, with
`record` and `record_sha256` added: the record is copied beside the table, `records/<run>.json`, and `record` is
that path relative to the table's folder (the builder's reading, G1). A run with no record is listed in `missing`.
`SHA256SUMS` holds one line per table file of the folder, the sha256, two spaces and the name; the records are
bound by `record_sha256`.

Usage: python -B -m validation.liquid_routing.exporter RECORDS_DIR FOLDER --arm K RUN [RUN ...] [--arm K RUN ...]
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

KIND = "liquid-routing engine table, version 1"
UNITS = {"amount": "fmol", "volume": "pL", "energy": "pJ", "time": "s"}
# TABLE §3: every key of every entry; the exporter adds the last two.
ENTRY = ("status", "world", "heat", "variant", "solver", "heat_id", "operators", "step_s", "steps", "t", "series",
         "events", "inputs", "definition", "checks", "restart", "digests", "host_patch", "largest_ion_change_fmol",
         "refusal", "source")  # fmt: skip
ADDED = ("record", "record_sha256")
SOURCE = ("engine_revision", "checkout_dirty", "snapshot", "snapshot_patch_sha256", "python", "numpy", "scipy", "jax",
          "blas_threads", "machine")  # fmt: skip


class ExportError(ValueError):
    """A record the table cannot carry as it is: the exporter's refusal, before any file is written."""


def record_name(run):
    if "/" in run or run.startswith(".") or not run:
        raise ExportError(f"a run name that is no file name: {run!r}")
    return f"{run}.json"


def entry_of(record, run):
    """The record's entry, checked to hold every TABLE §3 key the driver writes, and nothing else."""
    if record.get("run") != run:
        raise ExportError(f"the record of {run!r} names {record.get('run')!r}")
    entry = record["entry"]
    if set(entry) != set(ENTRY):
        raise ExportError(f"{run!r}: an entry holds {sorted(ENTRY)}, not {sorted(entry)}")
    if set(entry["source"]) != set(SOURCE):
        raise ExportError(f"{run!r}: a source holds {sorted(SOURCE)}, not {sorted(entry['source'])}")
    return dict(entry)


def table(records, folder, arm, runs):
    """One table document for `arm` from RECORDS/<run>.json, its records copied to FOLDER/records/."""
    records, folder = Path(records), Path(folder)
    if type(arm) is not int or not 0 <= arm <= 7:
        raise ExportError(f"arm is an integer 0 to 7 (0 for the rehearsal's table), not {arm!r}")
    if len(set(runs)) != len(runs):
        raise ExportError("a run is listed twice")
    doc = dict(kind=KIND, arm=arm, runs={}, missing=[], units=dict(UNITS))
    for run in runs:
        source = records / record_name(run)
        if not source.exists():
            doc["missing"].append(run)
            continue
        entry = entry_of(json.loads(source.read_text()), run)
        target = folder / "records" / record_name(run)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        entry["record"] = f"records/{record_name(run)}"
        entry["record_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        doc["runs"][run] = entry
    return doc


def export(records, folder, tables):
    """Write FOLDER/table_arm<k>.json for each {k: [runs]} of `tables`, then FOLDER/SHA256SUMS over every table
    file the folder holds. Returns {k: document}."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    docs = {arm: table(records, folder, arm, list(runs)) for arm, runs in tables.items()}
    for arm, doc in docs.items():
        text = json.dumps(doc, indent=1, sort_keys=True, allow_nan=True) + "\n"
        (folder / f"table_arm{arm}.json").write_text(text)
    lines = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
             for path in sorted(folder.glob("table_arm*.json"))]  # fmt: skip
    (folder / "SHA256SUMS").write_text("".join(lines))
    return docs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("records")
    parser.add_argument("folder")
    parser.add_argument("--arm", nargs="+", action="append", required=True, metavar=("K", "RUN"),
                        help="an arm and its runs, by name; repeated for each table")  # fmt: skip
    args = parser.parse_args(argv)
    tables = {}
    for group in args.arm:
        arm = int(group[0])
        if arm in tables:
            raise SystemExit(f"arm {arm} is given twice")
        tables[arm] = group[1:]
    docs = export(args.records, args.folder, tables)
    for arm, doc in docs.items():
        print(f"table_arm{arm}.json: {len(doc['runs'])} runs, {len(doc['missing'])} missing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
