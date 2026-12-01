"""The rotary-load-v2 exporter: driver records as version-2 engine tables.

Implements spec/CRITERIA.md §4 and baseline TABLE.md §1-§3:
- `kind`: `"rotary-load engine table, version 2"`
- `units`: adds `"gap": "1"` alongside the 8 baseline units
- Verifies turned-rotor completed Arms 3-5 runs carry `cycle_one_way_gap_relative`
- Verifies TABLE §4 echo invariant on runs refused before any row
- Refuses duplicate keys in input JSON records
- Writes `<folder>/table_arm<k>.json` (`table_arm0.json` with `--arm0`),
  `<folder>/records/<run>.json`, `record_sha256`, and `<folder>/SHA256SUMS`.

Usage:
  python -B -m validation.rotary_load_v2.driver.exporter INPUTS RECORDS FOLDER [--arm0] [--only ...]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from validation.rotary_load_v2.driver import worlds
from validation.rotary_load_v2.driver.runner import RECORD_KIND

TABLE_KIND = "rotary-load engine table, version 2"
UNITS = {
    "angle": "rad",
    "speed": "rad/s",
    "energy": "pJ",
    "amount": "fmol",
    "voltage": "mV",
    "time": "s",
    "gap": "1",
    "register_energy": "kBT",
    "register_count": "1",
}
ENTRY_KEYS = (
    "status",
    "world",
    "variant",
    "plant",
    "ids",
    "step_s",
    "steps",
    "seed",
    "execution",
    "t",
    "series",
    "lanes",
    "inputs",
    "definition",
    "checks",
    "restart",
    "host_patch",
    "refusal",
    "source",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(value):
    return json.dumps(value, indent=1, sort_keys=True, allow_nan=True) + "\n"


class ExportError(ValueError):
    """A record that the table cannot hold as CRITERIA.md §4 / TABLE.md require."""


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ExportError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def read_json_unique(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_pairs)


def checked(run, entry, inputs):
    """Validate an entry against CRITERIA.md §4 and TABLE.md §3-§4 before writing."""
    if entry["world"] != run["world"]:
        raise ExportError(
            f"{run['name']}: its record's world {entry['world']!r} "
            f"is not the run's {run['world']!r}"
        )
    block = inputs["worlds"][run["world"]]
    if "register" not in block and entry["status"] == "refused" and not entry["t"]:
        registered = worlds.expected_echo(block, entry["step_s"])
        if entry["inputs"] != registered:
            raise ExportError(
                f"{run['name']}: a run refused before any row echoes its world's block as "
                "registered, with its step_s, never the declaration submitted (TABLE.md §4)"
            )
    if (
        "register" not in block
        and entry["status"] == "completed"
        and block["rotor"]["turned"]
        and "cycle_one_way_gap_relative" not in entry["series"]
    ):
        raise ExportError(
            f"{run['name']}: turned-rotor completed run missing cycle_one_way_gap_relative "
            "(CRITERIA.md §4)"
        )
    return entry


def records_by_run(records_dir):
    """Return `{run name: record}` for every version-2 driver record in `records_dir`."""
    out = {}
    for path in sorted(Path(records_dir).glob("*.json")):
        try:
            record = read_json_unique(path)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("kind") == RECORD_KIND:
            out[record["run"]] = record
    return out


def export(inputs, records, folder, *, arm0=False, only=None):
    """Write version-2 tables, bound records, and SHA256SUMS; return `{table: sha256}`."""
    folder = Path(folder)
    runs = [r for r in inputs["runs"] if not only or r["name"] in only]
    arms = sorted({0} if arm0 else {r["arm"] for r in runs})
    for run in runs:  # Validate every record before writing any file.
        if run["name"] in records:
            checked(run, records[run["name"]]["entry"], inputs)
    (folder / "records").mkdir(parents=True, exist_ok=True)
    sums = {}
    for arm in arms:
        mine = [r for r in runs if arm0 or r["arm"] == arm]
        table = {
            "kind": TABLE_KIND,
            "arm": arm,
            "runs": {},
            "missing": [],
            "units": dict(UNITS),
        }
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
    (folder / "SHA256SUMS").write_text(
        "".join(f"{h}  {n}\n" for n, h in sorted(sums.items())), encoding="utf-8"
    )
    return sums


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("inputs")
    parser.add_argument("records")
    parser.add_argument("folder")
    parser.add_argument("--arm0", action="store_true", help="write one rehearsal table_arm0.json")
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args(argv)
    inputs = read_json_unique(args.inputs)
    sums = export(inputs, records_by_run(args.records), args.folder, arm0=args.arm0, only=args.only)
    for name, digest in sums.items():
        print(digest, name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
