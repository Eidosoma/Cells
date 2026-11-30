"""The rotary-load format sample (its spec folder's TABLE.md §7): the builder's own table code, run on invented worlds,
with every JSON number replaced by a meaningless one of its type and every string kept.

**Its runs,** each an invented world of the references' `inputs_invented.json` (the one file of their folder the
builder reads), or one of them changed as the run's kind needs, through the driver (validation/rotary_load/driver.py)
in a process of its own and the exporter (exporter.py):
- completed: a turned rotor at a held drive (arm 3, X2 on), finite pools (arm 4, X2 on), a free rotor under a
  two-level torque (arm 5, X2 on) and the register's lanes (arm 6);
- the restart (arm 4's support run, its two legs in two processes, X2 on);
- a plant with its `host_patch` (P6, a drag declared per Hz taken as per rad/s, on the per-Hz rung);
- a stopped run (P1, the population's work not booked: the rotor's energy ledger stops it, kind `check`);
- a refused run of each other kind, each of the world `inv-La-h` as registered: `domain` (a load share of 1.5,
  refused at the parse by its range), `definition` (a drag declared per "rpm", a convention the engine does not hold),
  each change made to the declaration submitted alone (the driver's `submitted` edits), so that the entry echoes the
  world's block and its `definition` holds the change (TABLE §4), and `harness` (the driver's time limit);
- the retry folder: an arm 4 run at its retry step and an arm 6 run at its retry seed, in `table-retry/`.

**The sample** stands in validation/rotary_load/format_sample/: `table/` (`table_arm3.json` to `table_arm6.json`,
`records/`, `SHA256SUMS`), `table-retry/` (`table_arm4.json`, `table_arm6.json`, `records/`, `SHA256SUMS`) and
`README.md`, which lists every key and type, to the leaf. Every number is replaced (an integer by 7, a real by 0.5,
`arm`, `steps`, `seed` and `step_index` among them); every string, boolean and null is kept, and each list keeps its
length. Each `record_sha256` and `SHA256SUMS` line is formed again over the replaced files, so the sample binds its
own files. The lead runs it from a frozen snapshot under /mnt, so that no record holds a home-folder path.

Usage (PYTHONPATH at the frozen snapshot, JAX_ENABLE_X64=1, JAX_PLATFORMS=cpu, ROTARY_LOAD_INPUTS the registered
inputs.json where the spec folder is not beside this module):
  python -B -m validation.rotary_load.sample jobs INVENTED_JSON WORK      (WORK/jobs, WORK/sample_inputs.json)
  python -B -m validation.rotary_load.sample run WORK [--only NAME ...]    (each job in its own process)
  python -B -m validation.rotary_load.sample write WORK SAMPLE_DIR        (the tables, replaced, and the README)
"""

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from validation.rotary_load import exporter
from validation.rotary_load.driver import JOB_KIND
from validation.rotary_load.jobs import jobs as jobs_of

COMPLETED = ("inv-La-h h=0.09375", "inv-Fa h=0.046875", "inv-Tf h=0.0234375", "inv-Ga")
RESTART = "inv-Fa h=0.0234375 restart"
PLANT = "inv-P6 inv-H h=0.09375"
STOPPED = "inv-P1 inv-La-0 h=0.005859375"
INTEGER, REAL = 7, 0.5
DOMAIN = [["model", "transporters", "populations", 0, "parameters", "load_share"], 1.5]
DEFINITION = [["model", "transporters", "rotors", 0, "drag", "per"], "rpm"]  # Each [path, value]: driver.declaration.


def sample_jobs(invented):
    """(table jobs, retry jobs, the sample's inputs): the module docstring's runs."""
    base = {job["run"]: job for job in jobs_of(invented)}
    table = [base[name] for name in (*COMPLETED, RESTART, PLANT, STOPPED)]
    source = base["inv-La-h h=0.09375"]
    domain = dict(copy.deepcopy(source), run="inv-La-h h=0.09375 domain", submitted=[DOMAIN])
    definition = dict(copy.deepcopy(source), run="inv-La-h h=0.09375 definition", submitted=[DEFINITION])
    harness = dict(copy.deepcopy(source), run="inv-La-h h=0.09375 harness", time_limit_step=2)
    table += [domain, definition, harness]
    retry_step = invented["retry"]["arm4_step_s"]
    fa = copy.deepcopy(base["inv-Fa h=0.046875"])
    fa.update(run=f"inv-Fa h={retry_step!r} retry", step_s=retry_step, role="judged")
    ga = copy.deepcopy(base["inv-Ga"])
    ga.update(run="inv-Ga retry", seed=invented["retry"]["arm6_seeds"]["inv-Ga"])
    retry = [fa, ga]
    worlds = dict(invented["worlds"])
    runs = [dict(name=j["run"], arm=j["arm"], world=j["world"], step=None if j["step_s"] is None else {"s": j["step_s"]},
                 role=j["role"], variant=j["variant"], plant=j["plant"], energy_check=j["energy_check"],
                 seed=j["seed"], expects=None) for j in (*table, *retry)]  # fmt: skip
    inputs = dict(schema=invented["schema"], worlds=worlds, runs=runs, retry=invented["retry"])
    return table, retry, inputs


def write_jobs(invented, work):
    table, retry, inputs = sample_jobs(invented)
    folder = Path(work) / "jobs"
    folder.mkdir(parents=True, exist_ok=True)
    for k, job in enumerate((*table, *retry)):
        job = dict(job, kind=JOB_KIND, registered=False)
        (folder / f"{k:03d}.job.json").write_text(json.dumps(job, indent=1) + "\n", encoding="utf-8")
    (Path(work) / "sample_inputs.json").write_text(json.dumps(inputs, indent=1) + "\n", encoding="utf-8")
    (Path(work) / "retry_runs.json").write_text(json.dumps([j["run"] for j in retry], indent=1) + "\n")
    print(len(table) + len(retry), "sample jobs")


def run(work, only=None):
    """Each job in its own process (`python -m validation.rotary_load.driver run`), its record in WORK/records."""
    folder = Path(work)
    (folder / "records").mkdir(parents=True, exist_ok=True)
    for path in sorted((folder / "jobs").glob("*.job.json")):
        job = json.loads(path.read_text(encoding="utf-8"))
        if only and job["run"] not in only:
            continue
        safe = job["run"].replace(" ", "_").replace("=", "_")
        started = time.time()
        done = subprocess.run([sys.executable, "-B", "-m", "validation.rotary_load.driver", "run", str(path),
                               str(folder / "records" / f"{safe}.json")], capture_output=True, text=True,
                              env=os.environ)  # fmt: skip
        (folder / "records" / f"{safe}.log").write_text(done.stdout + done.stderr, encoding="utf-8")
        print(job["run"], "exit", done.returncode, round(time.time() - started, 1), "s", flush=True)


def replaced(value):
    """value with every number replaced by INTEGER or REAL, every other leaf kept."""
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
    """Every leaf's path (lists as []) and type, into out {path: {types}}."""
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
        kind = ("null" if value is None else "boolean" if isinstance(value, bool) else "integer"
                if isinstance(value, int) else "real" if isinstance(value, float) else "string")  # fmt: skip
        out.setdefault(path, set()).add(kind)


def write(work, sample):
    """Export the sample's tables, replace their numbers, bind them again, and write the README."""
    folder, sample = Path(work), Path(sample)
    inputs = json.loads((folder / "sample_inputs.json").read_text(encoding="utf-8"))
    retry = set(json.loads((folder / "retry_runs.json").read_text()))
    records = exporter.records_by_run(folder / "records")
    names = [r["name"] for r in inputs["runs"]]
    exporter.export(inputs, records, sample / "table", only=[n for n in names if n not in retry])
    exporter.export(inputs, records, sample / "table-retry", only=sorted(retry))
    tables, record_files = {}, {}
    for sub in ("table", "table-retry"):
        for path in sorted((sample / sub / "records").glob("*.json")):
            data = replaced(json.loads(path.read_text(encoding="utf-8")))
            path.write_text(exporter.dump(data), encoding="utf-8")
            record_files[f"{sub}/records/{path.name}"] = data
        sums = {}
        for path in sorted((sample / sub).glob("table_arm*.json")):
            data = replaced(json.loads(path.read_text(encoding="utf-8")))
            for entry in data["runs"].values():
                entry["record_sha256"] = exporter.sha256(sample / sub / entry["record"])
            path.write_text(exporter.dump(data), encoding="utf-8")
            sums[path.name] = exporter.sha256(path)
            tables[f"{sub}/{path.name}"] = data
        (sample / sub / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sorted(sums.items())))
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
    kinds = sorted({(e["status"], (e["refusal"] or {}).get("kind")) for t in tables.values()
                    for e in t["runs"].values()})  # fmt: skip

    def listing(found):
        return "\n".join(f"| `{path}` | {', '.join(sorted(types))} |" for path, types in sorted(found.items()))

    text = f"""# The rotary-load format sample

The builder's own table code (validation/rotary_load/: worlds.py, driver.py, exporter.py, sample.py), run on invented
worlds, with every JSON number replaced by a meaningless one of its type (an integer by {INTEGER}, a real by {REAL}: `arm`,
`steps`, `seed` and `step_index` among them) and every string, boolean and null kept (TABLE.md §7). Each list keeps its
length, and each `record_sha256` and `SHA256SUMS` line is formed again over the replaced files. Nothing here is a
value of the engine's: no number, length, order or equality may be read from it.

**What it covers:** a completed run of each arm 3 to 6; a turned and a free rotor; a refused run of each kind
(`domain`, `definition`, `harness`) and a stopped run (`check`); the restart (`restart`); a plant with its `host_patch`;
the retry folder (`table-retry/`); and the register's lanes. The entries' (status, refusal kind) found:
{", ".join(f"({s}, {k})" for s, k in kinds)}.

**Files:** `table/table_arm3.json` to `table/table_arm6.json`, `table/records/<run name>.json`, `table/SHA256SUMS`;
`table-retry/table_arm4.json`, `table-retry/table_arm6.json`, `table-retry/records/`, `table-retry/SHA256SUMS`.
`SHA256SUMS` lists the tables alone, one line each: 64 lowercase hex digits, two spaces, the file's name.

## Every key and type of a table, to the leaf

`runs` is an object keyed by run name, written here as `<run>`; a list's items are written `[]`.

| Key | Type |
| --- | --- |
{listing(table_leaves)}

## Every key and type of a record, to the leaf

A record is the driver's (`kind`, `run`, `arm`, `job`, `entry`, `extra`); its `entry` is the table's entry without
`record` and `record_sha256`, and `extra` is recorded for the checker, never read by the judge.

| Key | Type |
| --- | --- |
{listing(record_leaves)}
"""
    (sample / "README.md").write_text(text, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    made = sub.add_parser("jobs")
    made.add_argument("invented")
    made.add_argument("work")
    ran = sub.add_parser("run")
    ran.add_argument("work")
    ran.add_argument("--only", nargs="+")
    wrote = sub.add_parser("write")
    wrote.add_argument("work")
    wrote.add_argument("sample")
    args = parser.parse_args(argv)
    if args.command == "jobs":
        write_jobs(json.loads(Path(args.invented).read_text(encoding="utf-8")), args.work)
    elif args.command == "run":
        run(args.work, args.only)
    else:
        write(args.work, args.sample)
    return 0


if __name__ == "__main__":
    sys.exit(main())
