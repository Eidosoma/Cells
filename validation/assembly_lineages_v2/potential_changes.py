"""FR-60's schedule check (docs/STATE_ENERGY_WORK_DESIGN.md §7, row H4): a saved run's potential
changes against its definition, read from the bundle alone (resolved_config.json and run.json).

The definition declares one schedule of kind `potential_change` with its times and sets; the run's
`potential_changes` block records each change it applied. They agree when the run holds exactly
the declared changes, in order: the same number (none missing, none extra), each of the kind and
the schedule declared, at the declared double time, from the set in force before it to the
declared set (D339's count, order and identity). Each disagreement is a finding, by name; an empty
list is agreement. It judges the record against the declaration, never the run's physics.

    python -m validation.assembly_lineages_v2.potential_changes BUNDLE
"""

import json
import sys
from pathlib import Path

KIND = "potential_change"


def declared(definition):
    """[(schedule index, time, the set before, the set after)] of the definition, in time order."""
    schedules = [s for s in definition["experiment"].get("schedules", []) if s["kind"] == KIND]
    out = []
    for s in schedules:
        before = {}
        for time, the_set in zip(s["times_s"], s["external_kT"], strict=True):
            out.append((s["index"], float(time), dict(before), dict(the_set)))
            before = the_set
    return sorted(out, key=lambda e: e[1])


def findings(definition, run_record):
    """The disagreements between a run's applied changes and its definition's, each by name."""
    expected = declared(definition)
    block = run_record.get("potential_changes")
    found = [] if block is None else list(block["changes"])
    out = []
    if len(found) != len(expected):
        out.append(f"count: {len(found)} changes recorded, {len(expected)} declared")
    for n, (record, (index, time, before, after)) in enumerate(zip(found, expected, strict=False)):
        where = f"change {n}"
        if record.get("change") != n:
            out.append(f"{where}: order: recorded as change {record.get('change')}")
        if record.get("kind") != KIND:
            out.append(f"{where}: kind: {record.get('kind')!r}, not {KIND!r}")
        if record.get("schedule") != index:
            out.append(f"{where}: schedule {record.get('schedule')}, not {index}")
        if record.get("time_s") != time:
            out.append(f"{where}: time {record.get('time_s')!r} s, not {time!r} s")
        if record.get("before_kT") != before or record.get("after_kT") != after:
            out.append(f"{where}: set: {record.get('before_kT')} -> {record.get('after_kT')}, "
                       f"not {before} -> {after}")  # fmt: skip
    return out


def check(bundle):
    """findings() of a saved bundle's definition and run record."""
    bundle = Path(bundle)
    definition = json.loads((bundle / "resolved_config.json").read_text())
    run_record = json.loads((bundle / "run.json").read_text())
    return findings(definition, run_record)


if __name__ == "__main__":
    problems = check(sys.argv[1])
    print("\n".join(problems) or "the changes are the definition's")
    sys.exit(1 if problems else 0)
