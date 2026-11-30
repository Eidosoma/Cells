"""The rotary-load exporter: the driver's records as the engine table (its spec folder's TABLE.md §1 to §3).

Each record (validation/rotary_load/driver.py) holds a run's entry. The exporter writes, for each arm of the runs it
is given, `<folder>/table_arm<k>.json` (`table_arm0.json` for the rehearsal), every record at
`<folder>/records/<run name>.json`, named in its entry's `record` by that path relative to the table and bound by
`record_sha256`, and `<folder>/SHA256SUMS`, one line per table (64 lowercase hex digits, two spaces, the file's name).
A run of the inputs file with no record is listed in its arm's `missing`. JSON is written with NaN and Infinity where
the engine produced them, never null, and never a duplicate key.

**TABLE §4 at export:** a run of arms 3 to 5 with no row was refused before any step (at parse, binding or
admission), so it echoes its world's block in the inputs file as registered, with its step_s, and never the declaration
it submitted, which its `definition` holds. The exporter refuses (ExportError) a record whose entry departs from that,
or whose `world` is not its run's, and then writes no file.

Usage: python -B -m validation.rotary_load.exporter INPUTS_JSON RECORDS_DIR FOLDER [--arm0] [--only NAME ...]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from validation.rotary_load import worlds

TABLE_KIND = "rotary-load engine table, version 1"
UNITS = {"angle": "rad", "speed": "rad/s", "energy": "pJ", "amount": "fmol", "voltage": "mV", "time": "s",
         "register_energy": "kBT", "register_count": "1"}  # fmt: skip
ENTRY_KEYS = ("status", "world", "variant", "plant", "ids", "step_s", "steps", "seed", "execution", "t", "series",
              "lanes", "inputs", "definition", "checks", "restart", "host_patch", "refusal", "source")  # fmt: skip


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(value):
    return json.dumps(value, indent=1, sort_keys=True, allow_nan=True) + "\n"


class ExportError(ValueError):
    """A record that the table cannot hold as TABLE.md says (the module docstring)."""


def checked(run, entry, inputs):
    """The entry of `run` as TABLE §4 holds it at export (the module docstring), or ExportError."""
    if entry["world"] != run["world"]:
        raise ExportError(f"{run['name']}: its record's world {entry['world']!r} is not the run's {run['world']!r}")
    block = inputs["worlds"][run["world"]]
    if "register" not in block and entry["status"] == "refused" and not entry["t"]:
        registered = worlds.expected_echo(block, entry["step_s"])
        if entry["inputs"] != registered:
            raise ExportError(
                f"{run['name']}: a run refused before any row echoes its world's block as registered, with its "
                "step_s, never the declaration submitted (TABLE.md §4)"
            )
    return entry


def records_by_run(records_dir):
    """{run name: record} of every record file in a folder (the driver's)."""
    out = {}
    for path in sorted(Path(records_dir).glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("kind", "").startswith("rotary-load engine run record"):
            out[record["run"]] = record
    return out


def export(inputs, records, folder, *, arm0=False, only=None):
    """Write the tables (the module docstring); {table name: sha256}."""
    folder = Path(folder)
    runs = [r for r in inputs["runs"] if not only or r["name"] in only]
    arms = sorted({0} if arm0 else {r["arm"] for r in runs})
    for run in runs:  # Every record is checked before any file is written.
        if run["name"] in records:
            checked(run, records[run["name"]]["entry"], inputs)
    (folder / "records").mkdir(parents=True, exist_ok=True)
    sums = {}
    for arm in arms:
        mine = [r for r in runs if arm0 or r["arm"] == arm]
        table = dict(kind=TABLE_KIND, arm=arm, runs={}, missing=[], units=dict(UNITS))
        for run in mine:
            record = records.get(run["name"])
            if record is None:
                table["missing"].append(run["name"])
                continue
            path = folder / "records" / f"{run['name']}.json"
            path.write_text(dump(record), encoding="utf-8")
            entry = {key: record["entry"][key] for key in ENTRY_KEYS}
            entry["record"] = f"records/{run['name']}.json"
            entry["record_sha256"] = sha256(path)
            table["runs"][run["name"]] = entry
        name = f"table_arm{arm}.json"
        (folder / name).write_text(dump(table), encoding="utf-8")
        sums[name] = sha256(folder / name)
    (folder / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sorted(sums.items())), encoding="utf-8")
    return sums


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("inputs")
    parser.add_argument("records")
    parser.add_argument("folder")
    parser.add_argument("--arm0", action="store_true", help="the rehearsal's one table, table_arm0.json")
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args(argv)
    inputs = json.loads(Path(args.inputs).read_text(encoding="utf-8"))
    sums = export(inputs, records_by_run(args.records), args.folder, arm0=args.arm0, only=args.only)
    for name, digest in sums.items():
        print(digest, name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
