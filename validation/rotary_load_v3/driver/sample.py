"""The rotary-load-v3 format sample (spec/CRITERIA.md §4, baseline TABLE.md §7).

Runs the builder's own driver and version-3 exporter cold (`JAX_ENABLE_COMPILATION_CACHE=false`)
on strictly invented worlds (either built-in pre-references invented worlds via `--builtin` or an
external `inputs_invented.json`), then replaces every JSON number by a meaningless number of its
type (`INTEGER = 7`, `REAL = 0.5`), recomputes `record_sha256` and `SHA256SUMS` over the replaced
files, and writes `format_sample/README.md` listing every key and type to the leaf.

Covers:
- Completed runs across Arms 3, 4, 5 (both free and turned rotors), and 6;
- `cycle_one_way_gap_relative` across Arms 3, 4, and 5 with `"units": {..., "gap": "1", ...}`;
- Two-process checkpoint restart (Arm 4 support run);
- Completed plants (`host_patch`: `P6`, `P22`) and stopped plant (`P1`, refusal kind `check`);
- Refused runs of every kind (`domain`, `definition`, `harness`);
- Retry folder `table-retry/` (`table_arm4.json` and `table_arm6.json`).

Usage (PYTHONPATH at a frozen snapshot or checkout, JAX_ENABLE_X64=1, JAX_PLATFORMS=cpu,
       JAX_ENABLE_COMPILATION_CACHE=false):
  python -B -m validation.rotary_load_v3.driver.sample jobs WORK --builtin
  python -B -m validation.rotary_load_v3.driver.sample jobs WORK --invented INVENTED_JSON
  python -B -m validation.rotary_load_v3.driver.sample run WORK [--only NAME ...]
  python -B -m validation.rotary_load_v3.driver.sample write WORK SAMPLE_DIR
"""

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

from validation.rotary_load_v3.driver import exporter, worlds
from validation.rotary_load_v3.driver.jobs import jobs as jobs_of
from validation.rotary_load_v3.driver.runner import JOB_KIND, cold_subprocess_env

INTEGER, REAL = 7, 0.5
SNAPSHOT_PLACEHOLDER = "/mnt/workspaces/Cells/rotary-load-v3-format-sample/snapshot"
DOMAIN_EDIT = [["model", "transporters", "populations", 0, "parameters", "load_share"], 1.5]
DEFINITION_EDIT = [["model", "transporters", "rotors", 0, "drag", "per"], "rpm"]


def _grid(end_s, step_s):
    n = round(end_s / step_s)
    return [k * step_s for k in range(n + 1)]


def sample_invented_inputs():
    """Strictly invented fast worlds (distinct from v1/v2/v3) covering the full version-3 schema."""
    t_k = 292.15  # Distinct from v1 (298.15 K), v2/v3 (300.15 K), and v2 sample (293.15 K).
    out3 = _grid(0.5, 0.125)
    out4 = _grid(1.25, 0.125)
    out5 = _grid(1.25, 0.125)
    sw5 = [0.25, 0.5, 0.75, 1.0]

    def _two_level(a, b):
        return [[0.0, a], *([t, b if i % 2 == 0 else a] for i, t in enumerate(sw5))]

    inv_worlds = {
        "inv-L-h": {
            "end_s": 0.5,
            "execution": {"material_tolerance_fmol": 1e-11},
            "ion": {
                "held": True,
                "start_mM": {"N": 0.5, "P": 32.0},
                "valence": 0,
                "volumes_pL": None,
            },
            "lock": [[0.0, 0]],
            "membrane": None,
            "outputs_s": out3,
            "population": {
                "capacity_fmol_s": 1.5e-8,
                "load_share": 0.5,
                "slip": None,
                "steps_per_turn": 5,
                "voltage_share": 0.5,
            },
            "rotor": {
                "count": 1,
                "drag": {"per": "rad_per_s", "value": 0.002},
                "turned": True,
            },
            "temperature_K": t_k,
            "torque_pN_nm": [[0.0, 0.0]],
        },
        "inv-H": {
            "end_s": 0.5,
            "execution": {"material_tolerance_fmol": 1e-11},
            "ion": {
                "held": True,
                "start_mM": {"N": 0.5, "P": 32.0},
                "valence": 0,
                "volumes_pL": None,
            },
            "lock": [[0.0, 0]],
            "membrane": None,
            "outputs_s": out3,
            "population": {
                "capacity_fmol_s": 1.5e-8,
                "load_share": 0.5,
                "slip": None,
                "steps_per_turn": 5,
                "voltage_share": 0.5,
            },
            "rotor": {
                "count": 1,
                "drag": {"per": "Hz", "value": 0.15},
                "turned": True,
            },
            "temperature_K": t_k,
            "torque_pN_nm": [[0.0, 0.0]],
        },
        "inv-W4": {
            "compare_s": [t for t in out4 if t > 0.0],
            "end_s": 1.25,
            "execution": {"material_tolerance_fmol": 1e-11},
            "ion": {
                "held": False,
                "start_mM": {"N": 0.4, "P": 12.0},
                "valence": 1,
                "volumes_pL": {"N": 0.002, "P": 0.05},
            },
            "lock": [[0.0, 0], [0.75, 1], [1.0, 0]],
            "membrane": {"capacitance_pF": 0.35, "start_voltage_mV": 25.0},
            "outputs_s": out4,
            "population": {
                "capacity_fmol_s": 2.0e-6,
                "load_share": 0.5,
                "slip": None,
                "steps_per_turn": 6,
                "voltage_share": 0.5,
            },
            "rotor": {
                "count": 64,
                "drag": {"per": "rad_per_s", "value": 0.25},
                "turned": True,
            },
            "temperature_K": t_k,
            "torque_pN_nm": [[0.0, 0.0], [0.5, -18.0]],
        },
        "inv-T5f": {
            "end_s": 1.25,
            "execution": {"material_tolerance_fmol": 1e-11},
            "ion": None,
            "lock": [[0.0, 0]],
            "membrane": None,
            "outputs_s": out5,
            "population": None,
            "rotor": {
                "count": 1,
                "drag": {"per": "Hz", "value": 18.0},
                "turned": False,
            },
            "temperature_K": t_k,
            "torque_pN_nm": _two_level(0.0, 3.5),
        },
        "inv-T5c": {
            "end_s": 1.25,
            "execution": {"material_tolerance_fmol": 1e-11},
            "ion": {
                "held": True,
                "start_mM": {"N": 0.5, "P": 32.0},
                "valence": 0,
                "volumes_pL": None,
            },
            "lock": [[0.0, 0]],
            "membrane": None,
            "outputs_s": out5,
            "population": {
                "capacity_fmol_s": 1.5e-8,
                "load_share": 0.5,
                "slip": None,
                "steps_per_turn": 5,
                "voltage_share": 0.5,
            },
            "rotor": {
                "count": 1,
                "drag": {"per": "rad_per_s", "value": 0.01},
                "turned": True,
            },
            "temperature_K": t_k,
            "torque_pN_nm": _two_level(-1.5, -4.5),
        },
        "inv-G6": {
            "end_s": 2.0,
            "register": {
                "drive_kBT": 3.1,
                "drive_share": 0.5,
                "lanes": 16,
                "load_kBT": 1.4,
                "load_share": 0.5,
                "rate_per_s": 6.0,
                "states": 3,
            },
            "temperature_K": t_k,
        },
    }

    def _r(name, arm, world, role, *, step_s=None, plant=None, variant=None, seed=None, x2=True):
        return {
            "arm": arm,
            "energy_check": {"cap": 0.002} if x2 else None,
            "expects": None,
            "name": name,
            "plant": plant,
            "role": role,
            "seed": seed,
            "step": None if step_s is None else {"s": step_s},
            "variant": variant,
            "world": world,
        }

    runs = [
        _r("inv-L-h h=0.125", 3, "inv-L-h", "judged", step_s=0.125),
        _r("inv-W4 h=0.0625", 4, "inv-W4", "judged", step_s=0.0625),
        _r(
            "inv-W4 h=0.0625 restart",
            4,
            "inv-W4",
            "support",
            step_s=0.0625,
            variant="restart at 0.5 s",
        ),
        _r("inv-T5f h=0.0625", 5, "inv-T5f", "judged", step_s=0.0625),
        _r("inv-T5c h=0.0625", 5, "inv-T5c", "judged", step_s=0.0625),
        _r("inv-G6", 6, "inv-G6", "judged", seed=93000001, x2=False),
        _r(
            "inv-P1 inv-L-h h=0.125",
            3,
            "inv-L-h",
            "plant",
            step_s=0.125,
            plant="P1",
            variant="the population's work on its rotor is not booked",
            x2=False,
        ),
        _r(
            "inv-P6 inv-H h=0.125",
            3,
            "inv-H",
            "plant",
            step_s=0.125,
            plant="P6",
            variant="a drag declared per Hz taken as per rad/s",
            x2=False,
        ),
        _r(
            "inv-P22 inv-L-h h=0.125",
            3,
            "inv-L-h",
            "plant",
            step_s=0.125,
            plant="P22",
            variant=(
                "the one-way forward flux scaled by 1 + 2^-20 while the booked net is unchanged"
            ),
            x2=False,
        ),
    ]
    return {
        "schema": worlds.SCHEMA,
        "worlds": inv_worlds,
        "runs": runs,
        "retry": {"arm4_step_s": 0.03125, "arm6_seeds": {"inv-G6": 93000011}},
    }


def _select_sample_jobs(invented):
    """Select one representative set of sample + retry jobs from any version-3 invented inputs."""
    all_jobs = jobs_of(invented)
    for j in all_jobs:
        if worlds.registered(j["block"]) is not None:
            raise worlds.WorldError(
                f"format sample refused: world {j['world']!r} matches a registered world"
            )

    def _first(pred, desc):
        for j in all_jobs:
            if pred(j):
                return j
        raise KeyError(f"format sample requires {desc}")

    def _optional(pred):
        for j in all_jobs:
            if pred(j):
                return j
        return None

    arm3_turned = _first(
        lambda j: j["arm"] == 3 and j["role"] == "judged" and j["block"]["rotor"]["turned"],
        "a judged Arm 3 turned-rotor run",
    )
    arm4_restart = _first(
        lambda j: (
            j["arm"] == 4
            and j["role"] == "support"
            and (j["variant"] or "").startswith("restart at ")
        ),
        "an Arm 4 support restart run",
    )
    arm4_judged = _first(
        lambda j: j["arm"] == 4 and j["role"] == "judged" and j["world"] == arm4_restart["world"],
        "a judged Arm 4 run on the restart world",
    )
    arm5_free = _first(
        lambda j: j["arm"] == 5 and j["role"] == "judged" and not j["block"]["rotor"]["turned"],
        "a judged Arm 5 free-rotor run",
    )
    arm5_turned = _optional(
        lambda j: j["arm"] == 5 and j["role"] == "judged" and j["block"]["rotor"]["turned"]
    )
    arm6_judged = _first(
        lambda j: j["arm"] == 6 and j["role"] == "judged",
        "a judged Arm 6 register run",
    )
    plant_p1 = _first(lambda j: j["plant"] == "P1", "plant P1 (stopped check refusal)")
    plant_p6 = _first(lambda j: j["plant"] == "P6" and j["arm"] == 3, "plant P6 in Arm 3")
    plant_p22 = _optional(lambda j: j["plant"] == "P22")

    table = [arm3_turned, arm4_judged, arm4_restart, arm5_free]
    if arm5_turned is not None:
        table.append(arm5_turned)
    table.extend([arm6_judged, plant_p6, plant_p1])
    if plant_p22 is not None:
        table.append(plant_p22)

    base = arm3_turned
    domain = dict(copy.deepcopy(base), run=f"{base['run']} domain", submitted=[DOMAIN_EDIT])
    definition = dict(
        copy.deepcopy(base), run=f"{base['run']} definition", submitted=[DEFINITION_EDIT]
    )
    harness = dict(copy.deepcopy(base), run=f"{base['run']} harness", time_limit_step=2)
    table += [domain, definition, harness]

    retry_step = invented["retry"]["arm4_step_s"]
    r4 = copy.deepcopy(arm4_judged)
    r4.update(run=f"{r4['world']} h={retry_step!r} retry", step_s=retry_step, role="judged")
    r6 = copy.deepcopy(arm6_judged)
    r6.update(
        run=f"{r6['world']} retry",
        seed=invented["retry"]["arm6_seeds"][r6["world"]],
    )
    retry = [r4, r6]

    sample_runs = [
        {
            "name": j["run"],
            "arm": j["arm"],
            "world": j["world"],
            "step": None if j["step_s"] is None else {"s": j["step_s"]},
            "role": j["role"],
            "variant": j["variant"],
            "plant": j["plant"],
            "energy_check": j["energy_check"],
            "seed": j["seed"],
            "expects": None,
        }
        for j in (*table, *retry)
    ]
    sample_inputs = {
        "schema": invented.get("schema", worlds.SCHEMA),
        "worlds": dict(invented["worlds"]),
        "runs": sample_runs,
        "retry": invented["retry"],
    }
    return table, retry, sample_inputs


def write_jobs(invented, work):
    table, retry, inputs = _select_sample_jobs(invented)
    folder = Path(work) / "jobs"
    folder.mkdir(parents=True, exist_ok=True)
    for k, job in enumerate((*table, *retry)):
        job = dict(job, kind=JOB_KIND, registered=False)
        (folder / f"{k:03d}.job.json").write_text(
            json.dumps(job, indent=1) + "\n", encoding="utf-8"
        )
    (Path(work) / "sample_inputs.json").write_text(
        json.dumps(inputs, indent=1) + "\n", encoding="utf-8"
    )
    (Path(work) / "retry_runs.json").write_text(
        json.dumps([j["run"] for j in retry], indent=1) + "\n", encoding="utf-8"
    )
    print(len(table) + len(retry), "sample jobs")


def run(work, only=None):
    """Run each sample job cold in its own process."""
    folder = Path(work)
    (folder / "records").mkdir(parents=True, exist_ok=True)
    env = cold_subprocess_env()
    for path in sorted((folder / "jobs").glob("*.job.json")):
        job = json.loads(path.read_text(encoding="utf-8"))
        if only and job["run"] not in only:
            continue
        safe = job["run"].replace(" ", "_").replace("=", "_")
        started = time.time()
        done = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "validation.rotary_load_v3.driver",
                "run",
                str(path),
                str(folder / "records" / f"{safe}.json"),
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        (folder / "records" / f"{safe}.log").write_text(done.stdout + done.stderr, encoding="utf-8")
        print(job["run"], "exit", done.returncode, round(time.time() - started, 1), "s", flush=True)
        if done.returncode != 0:
            raise RuntimeError(f"sample job {job['run']!r} exited {done.returncode}: {done.stderr}")


def replaced(value):
    """Replace every JSON number with INTEGER or REAL, preserving strings, booleans, and null."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return INTEGER
    if isinstance(value, float):
        return REAL
    if isinstance(value, list):
        return [replaced(v) for v in value]
    return {k: replaced(v) for k, v in value.items()}


def leaves(value, path, out):
    """Collect every leaf path (lists as `[]`) and its JSON types."""
    if isinstance(value, dict):
        if not value:
            out.setdefault(path, set()).add("object (empty)")
        for k, v in value.items():
            leaves(v, f"{path}.{k}" if path else k, out)
    elif isinstance(value, list):
        if not value:
            out.setdefault(path + "[]", set()).add("list (empty)")
        for v in value:
            leaves(v, path + "[]", out)
    else:
        kind = (
            "null"
            if value is None
            else "boolean"
            if isinstance(value, bool)
            else "integer"
            if isinstance(value, int)
            else "real"
            if isinstance(value, float)
            else "string"
        )
        out.setdefault(path, set()).add(kind)


def _scrub_source(source_obj):
    """Ensure format-sample `source.snapshot` never leaks local home paths (D376 privacy)."""
    if isinstance(source_obj, dict) and isinstance(source_obj.get("snapshot"), str):
        if "/home/" in source_obj["snapshot"] or "/Users/" in source_obj["snapshot"]:
            source_obj["snapshot"] = SNAPSHOT_PLACEHOLDER
            source_obj["checkout_dirty"] = False


def write(work, sample):
    """Export version-3 tables, replace numbers, re-bind hashes, and write README.md."""
    folder, sample = Path(work), Path(sample)
    inputs = exporter.read_json_unique(folder / "sample_inputs.json")
    retry = set(json.loads((folder / "retry_runs.json").read_text(encoding="utf-8")))
    records = exporter.records_by_run(folder / "records")
    names = [r["name"] for r in inputs["runs"]]
    exporter.export(inputs, records, sample / "table", only=[n for n in names if n not in retry])
    exporter.export(inputs, records, sample / "table-retry", only=sorted(retry))
    tables, record_files = {}, {}
    for sub in ("table", "table-retry"):
        for path in sorted((sample / sub / "records").glob("*.json")):
            data = replaced(exporter.read_json_unique(path))
            _scrub_source(data.get("entry", {}).get("source"))
            path.write_text(exporter.dump(data), encoding="utf-8")
            record_files[f"{sub}/records/{path.name}"] = data
        sums = {}
        for path in sorted((sample / sub).glob("table_arm*.json")):
            data = replaced(exporter.read_json_unique(path))
            for entry in data["runs"].values():
                _scrub_source(entry.get("source"))
                entry["record_sha256"] = exporter.sha256(sample / sub / entry["record"])
            path.write_text(exporter.dump(data), encoding="utf-8")
            sums[path.name] = exporter.sha256(path)
            tables[f"{sub}/{path.name}"] = data
        (sample / sub / "SHA256SUMS").write_text(
            "".join(f"{h}  {n}\n" for n, h in sorted(sums.items())), encoding="utf-8"
        )
    readme(sample, tables, record_files)
    listing = sorted(str(p.relative_to(sample)) for p in sample.rglob("*") if p.is_file())
    print("\n".join(listing))


def readme(sample, tables, records):
    table_leaves, record_leaves = {}, {}
    for table in tables.values():
        for entry in table["runs"].values():
            leaves(dict(table, runs={"<run>": entry}), "", table_leaves)
    for data in records.values():
        leaves(data, "", record_leaves)
    kinds = sorted(
        {
            (e["status"], (e["refusal"] or {}).get("kind"))
            for t in tables.values()
            for e in t["runs"].values()
        }
    )

    def listing(found):
        return "\n".join(
            f"| `{path}` | {', '.join(sorted(types))} |" for path, types in sorted(found.items())
        )

    text = f"""# The `rotary-load-v3` format sample (`version 3`)

Generated by `validation/rotary_load_v3/driver/` (`worlds.py`, `runner.py`, `exporter.py`,
`sample.py`) cold (`JAX_ENABLE_COMPILATION_CACHE=false`) on strictly invented worlds, with every
JSON number replaced by a meaningless number of its type (integer -> `{INTEGER}`, real -> `{REAL}`,
including `arm`, `steps`, `seed`, and `step_index`) and every string, boolean, and null preserved
(`CRITERIA.md §4`, baseline `TABLE.md §7`). Every list keeps its length, and `record_sha256` and
`SHA256SUMS` are recomputed over the replaced files. Nothing here is a real engine value: no number,
length, order, or equality may be read from it.

**What it covers:**
- `kind`: `"rotary-load engine table, version 3"` and `units.gap: "1"` in every table;
- Completed runs of Arms 3, 4, 5 (both free and turned rotors), and 6;
- `series.cycle_one_way_gap_relative` across Arms 3, 4, and 5 turned rotors;
- Two-process checkpoint restart (`restart`);
- Completed plants (`host_patch`: `P6`, `P22`) and stopped plant (`P1`, refusal kind `check`);
- Refused runs of every kind (`domain`, `definition`, `harness`);
- Retry folder `table-retry/` (`table_arm4.json` and `table_arm6.json`);
- Register lanes (`lanes.*`, Arm 6).

Entries' `(status, refusal.kind)` pairs covered:
{", ".join(f"({s}, {k})" for s, k in kinds)}.

**Files:** `table/table_arm3.json` to `table/table_arm6.json`, `table/records/<run name>.json`,
`table/SHA256SUMS`; `table-retry/table_arm4.json`, `table-retry/table_arm6.json`,
`table-retry/records/`, `table-retry/SHA256SUMS`.

## Every key and type of a table, to the leaf

`runs` is an object keyed by run name, written here as `<run>`; list elements are written `[]`.

| Key | Type |
| --- | --- |
{listing(table_leaves)}

## Every key and type of a record, to the leaf

A record holds `kind`, `run`, `arm`, `job`, `entry`, and `extra`; `entry` is the table's entry
without `record` and `record_sha256`, and `extra` is recorded for the checker, never read by the
judge.

| Key | Type |
| --- | --- |
{listing(record_leaves)}
"""
    (sample / "README.md").write_text(text, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    made = sub.add_parser("jobs")
    made.add_argument("work", help="working directory for jobs and records")
    group = made.add_mutually_exclusive_group(required=True)
    group.add_argument("--builtin", action="store_true", help="use built-in invented sample worlds")
    group.add_argument("--invented", help="path to inputs_invented.json")
    ran = sub.add_parser("run")
    ran.add_argument("work")
    ran.add_argument("--only", nargs="+")
    wrote = sub.add_parser("write")
    wrote.add_argument("work")
    wrote.add_argument("sample")
    args = parser.parse_args(argv)
    if args.command == "jobs":
        invented = (
            sample_invented_inputs() if args.builtin else exporter.read_json_unique(args.invented)
        )
        write_jobs(invented, args.work)
    elif args.command == "run":
        run(args.work, args.only)
    else:
        write(args.work, args.sample)
    return 0


if __name__ == "__main__":
    sys.exit(main())
