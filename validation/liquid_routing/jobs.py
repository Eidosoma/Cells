"""Liquid routing's jobs: the driver's job files for a set of runs, and a launcher that runs them, one process per
job, one thread each, pinned to the given CPUs, then exports their tables.

- `registered INPUTS OUT`: every registered run of inputs.json, its arm 7 pairs (takeover_pairs.json, the map), and
  the retry runs a retry_owed.json names (amendment 4 item 2, V3), each a judged job: for the lead's launch from the
  registration tag's frozen snapshot (the protocol's §5, steps 12 and 13). The builder runs none before the run tag.
- `rehearsal INPUTS_INVENTED OUT`: the rehearsal's runs (CRITERIA §10): inputs_invented.json's, and the builder's
  invented pair, labelled development runs.
- `run OUT --cpus 22,23`: every job of OUT/jobs without a record in OUT/records, in lanes of one CPU each, cold (no
  compilation cache), each its own process; logs in OUT/logs, one line per job in OUT/runs.log.
- `export OUT FOLDER`: the tables of OUT's jobs (exporter.py), one per arm, with SHA256SUMS.

A job: {kind, run, arm, world, block, step_s, heat, variant, role, expects, judged, pair, definition,
time_limit_step}. A world's run takes its block (the spec's schema) and its step, heat and variant; an arm 7 side
takes its definition and its pair ({name, side, records: the map's meanings}). The driver acts on those, never on the
name (amendment 5 D9, C14).
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from validation.liquid_routing import driver, exporter, takeover

HERE = Path(__file__).resolve().parent
NO_CACHE = {"JAX_COMPILATION_CACHE_DIR": "", "JAX_ENABLE_COMPILATION_CACHE": "false"}
THREADS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def job(run, arm, *, world, block=None, step_s=None, heat=None, variant=None, role="judged", expects=None,
        judged=False, pair=None, definition=None, time_limit_step=None):  # fmt: skip
    return dict(kind=driver.JOB_KIND, run=run, arm=arm, world=world, block=block, step_s=step_s, heat=heat,
                variant=variant, role=role, expects=expects, judged=judged, pair=pair, definition=definition,
                time_limit_step=time_limit_step)  # fmt: skip


def world_jobs(inputs, *, judged, names=None):
    """A job for each run of an inputs document (inputs.json's schema), or those in `names`."""
    out = []
    for r in inputs["runs"]:
        if names is not None and r["name"] not in names:
            continue
        out.append(job(r["name"], r["arm"], world=r["world"], block=inputs["worlds"][r["world"]],
                       step_s=r["step"]["s"], heat=r["heat"], variant=r["variant"], role=r["role"],
                       expects=r["expects"], judged=judged))  # fmt: skip
    return out


RETRY_STEP = {1: {"exact": 0.125, "default": 0.0078125}, 2: {"exact": 0.125, "default": 0.125}, 5: 0.03125,
              6: 0.0625}  # Amendment 4 item 2's table of retry steps.  # fmt: skip


def retry_jobs(inputs, owed, *, judged):
    """The retry runs `owed` names (V3: a retry run is registered when owed; its variant null, R7), each echoing
    its world's block at its own step (amendment 4 item 2)."""
    out = []
    for name in owed["runs"]:
        if not name.endswith(" retry"):
            raise ValueError(f"a retry run's name ends ' retry': {name!r}")
        base = name.removesuffix(" retry").split(" ")
        world = base[0]
        arm = next(r["arm"] for r in inputs["runs"] if r["world"] == world and r["role"] == "judged")
        if arm in (1, 2):
            heat = base[1]
            step = RETRY_STEP[arm][heat]
        else:
            heat = next(r["heat"] for r in inputs["runs"] if r["world"] == world)
            step = RETRY_STEP[arm]
        out.append(job(name, arm, world=world, block=inputs["worlds"][world], step_s=step, heat=heat, variant=None,
                       role="judged", judged=judged))  # fmt: skip
    return out


def every_retry(inputs):
    """The name of every retry run amendment 4 item 2's rule can register, for the parse gate (V3 registers only the
    owed ones, from retry_owed.json)."""
    judged = [r for r in inputs["runs"] if r["role"] == "judged"]
    starts = sorted({r["world"] for r in judged if r["arm"] == 1})
    defaults = sorted({r["world"] for r in judged if r["arm"] == 1 and r["heat"] == "default"})
    arm2 = sorted({r["world"] for r in judged if r["arm"] == 2})
    arm5 = sorted({r["world"] for r in judged if r["arm"] == 5 and r["world"] != "H5"})
    arm6 = sorted({r["world"] for r in judged if r["arm"] == 6 and r["world"] != "J0"})
    return ([f"{w} exact j=4 retry" for w in starts] + [f"{w} default j=4 retry" for w in defaults]
            + [f"{w} {heat} j=3 retry" for w in arm2 for heat in ("exact", "default")]
            + [f"{w} h=0.03125 retry" for w in arm5] + [f"{w} h=0.0625 retry" for w in arm6])  # fmt: skip


def pair_jobs(pairs, mapping, names, *, judged):
    """Both sides of each pair in `names`: the wash side as filed, the router side made from it."""
    out = []
    for name in names:
        wash = pairs[name]
        records = mapping["pairs"][name]["records"]
        for side, definition in (("wash", wash), ("router", takeover.router_side(wash))):
            out.append(job(f"{name} {side}", 7, world=name, definition=definition, judged=judged,
                           pair=dict(name=name, side=side, records=records)))  # fmt: skip
    return out


def write_jobs(jobs, out):
    folder = Path(out) / "jobs"
    folder.mkdir(parents=True, exist_ok=True)
    for one in jobs:
        (folder / exporter.record_name(one["run"])).write_text(json.dumps(one, indent=1) + "\n")
    return folder


def load_jobs(out):
    return [json.loads(p.read_text()) for p in sorted((Path(out) / "jobs").glob("*.json"))]


def run_jobs(out, cpus, *, python=sys.executable, src=None, arms=None, skip_arms=()):
    """Every job of OUT/jobs without a record, in lanes of one CPU each (the module docstring). `src`: the engine's
    source tree to run (arm 6's from the lift branch, V4), this checkout's by default; the tooling is this one's.
    `arms` and `skip_arms` choose the jobs by arm, so that one set of jobs runs on two engines."""
    out = Path(out)
    todo = [j for j in load_jobs(out) if not (out / "records" / exporter.record_name(j["run"])).exists()
            and (arms is None or j["arm"] in arms) and j["arm"] not in skip_arms]  # fmt: skip
    (out / "records").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    free, lock = list(cpus), threading.Lock()
    env = os.environ | THREADS | NO_CACHE
    root = HERE.parents[1]
    env["PYTHONPATH"] = os.pathsep.join([str(Path(src) if src else root / "src"), str(root)])

    def one(item):
        with lock:
            cpu = free.pop()
        try:
            name = item["run"]
            started = time.time()
            done = subprocess.run(["taskset", "-c", str(cpu), python, "-B", "-m", "validation.liquid_routing.driver",
                                   "run", str(out / "jobs" / exporter.record_name(name)),
                                   str(out / "records" / exporter.record_name(name))],
                                  capture_output=True, text=True, env=env)  # fmt: skip
            (out / "logs" / f"{name}.log").write_text(done.stdout + done.stderr)
            line = f"{name}: exit {done.returncode}, {time.time() - started:.1f} s, CPU {cpu}\n"
            with lock, (out / "runs.log").open("a") as f:
                f.write(line)
            return name, done.returncode
        finally:
            with lock:
                free.append(cpu)

    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        return list(pool.map(one, todo))


def parse_jobs(out, cpus, *, python=sys.executable, src=None):
    """`driver parse` for every job of OUT/jobs, into OUT/parsed, in lanes of one CPU each (no step). `src`: the
    engine's source tree (the lift branch's for arm 6)."""
    out = Path(out)
    (out / "parsed").mkdir(parents=True, exist_ok=True)
    free, lock = list(cpus), threading.Lock()
    env = os.environ | THREADS | NO_CACHE
    root = HERE.parents[1]
    env["PYTHONPATH"] = os.pathsep.join([str(Path(src) if src else root / "src"), str(root)])

    def one(item):
        with lock:
            cpu = free.pop()
        try:
            name = exporter.record_name(item["run"])
            done = subprocess.run(["taskset", "-c", str(cpu), python, "-B", "-m", "validation.liquid_routing.driver",
                                   "parse", str(out / "jobs" / name), str(out / "parsed" / name)],
                                  capture_output=True, text=True, env=env)  # fmt: skip
            return item["run"], done.returncode, done.stderr[-500:]
        finally:
            with lock:
                free.append(cpu)

    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        return list(pool.map(one, load_jobs(out)))


# The parse gate's named exceptions (the lead, 28 November 2026): a world that parses only on the lift branch or
# only from builder A's c8, and the arm 7 side the label owner refuses beside the router until c8 (A-FORMS A1).
EXCEPTIONS = {
    "J0": "parses on lr-lift only",
    "J1": "parses on lr-lift only",
    "F1L": "parses from lr-engine's c8",
    "F6L": "parses from lr-engine's c8",
    "labelled twins True router": "parses from lr-engine's c8 (the label owner refuses the router until then)",
    f"{takeover.REHEARSAL_PAIR} router": "parses from lr-engine's c8 (the label owner refuses the router until then)",
}


def gate_verdict(item, record):
    """(verdict, what) of one parse-only pass against what the gate asks (the lead, 28 November 2026): every
    registered world parses, with its echo exact, unless its run expects a refusal at parse (role "expected
    refusal"), which must be refused with that kind; a refusal of a named exception is "excepted". The verdict
    names the refusal, never a value."""
    from validation.liquid_routing import worlds

    status = record["status"]
    if status == "parsed":
        bad = [] if item.get("block") is None else worlds.departures(
            record["inputs"], worlds.expected_echo(worlds.no_router(item["block"]) if item.get("variant") ==
                                                   driver.NO_ROUTER else item["block"], item["step_s"]))  # fmt: skip
        what = "parsed, echo " + ("exact" if not bad else f"departs at {bad}")
        expected = item.get("role") != "expected refusal" and not bad
    elif status == "refused":
        refusal = record["refusal"]
        what = f"refused, kind {refusal['kind']}, name {refusal.get('name')!r}"
        expects = item.get("expects") or {}
        expected = item.get("role") == "expected refusal" and refusal["kind"] == expects.get("kind")
    else:
        what, expected = f"{status}: {record.get('why', '')[:120]}", False
    if expected:
        return "ok", what
    key = item["run"] if item.get("pair") is not None else item["world"]
    if key in EXCEPTIONS and status != "parsed":
        return "excepted", f"{what} ({EXCEPTIONS[key]})"
    return "UNEXPECTED", what


def parse_report(out):
    """Each job's parse-only outcome and the gate's verdict on it. No value."""
    out, lines = Path(out), []
    for item in load_jobs(out):
        path = out / "parsed" / exporter.record_name(item["run"])
        if not path.exists():
            lines.append(f"UNEXPECTED {item['run']}: no parse record")
            continue
        verdict, what = gate_verdict(item, json.loads(path.read_text()))
        lines.append(f"{verdict} {item['run']}: {what}")
    return lines


def export_jobs(out, folder, *, rehearsal=False):
    """The tables of OUT's jobs: one per arm, or, for the rehearsal, one table_arm0.json holding every run
    (amendment 4 item 8)."""
    tables = {}
    for one in load_jobs(out):
        tables.setdefault(0 if rehearsal else one["arm"], []).append(one["run"])
    return exporter.export(Path(out) / "records", folder, tables)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("registered")
    one.add_argument("inputs")
    one.add_argument("out")
    one.add_argument("--retry-owed")
    one.add_argument("--pairs", default=str(HERE / "takeover_pairs.json"))
    one.add_argument("--map", default=str(HERE / "takeover_map.json"))
    one.add_argument("--phase", type=int, choices=(1, 2), required=True,
                     help="1: arms 1 to 5 and 7; 2: arm 6 alone (the protocol's §5, steps 12 and 13)")
    two = sub.add_parser("rehearsal")
    two.add_argument("inputs_invented")
    two.add_argument("out")
    two.add_argument("--pairs", default=str(HERE / "takeover_pairs.json"))
    two.add_argument("--map", default=str(HERE / "takeover_map_rehearsal.json"))
    three = sub.add_parser("run")
    three.add_argument("out")
    three.add_argument("--cpus", required=True)
    three.add_argument("--src", help="the engine's source tree (arm 6's: the lift branch's src)")
    three.add_argument("--arms", type=int, nargs="+", help="run only these arms' jobs")
    three.add_argument("--skip-arms", type=int, nargs="+", default=(), help="leave these arms' jobs out")
    four = sub.add_parser("export")
    four.add_argument("out")
    four.add_argument("folder")
    four.add_argument("--rehearsal", action="store_true", help="one table_arm0.json holding every run")
    five = sub.add_parser("parse", help="the parse gate: parse-only passes, no step; pass or refuse, by name only")
    five.add_argument("inputs")
    five.add_argument("out")
    five.add_argument("--cpus", required=True)
    five.add_argument("--pairs", default=str(HERE / "takeover_pairs.json"))
    five.add_argument("--src", help="the engine's source tree (the lift branch's, for arm 6's worlds)")
    five.add_argument("--arms", type=int, nargs="+", help="parse only these arms' runs")
    args = parser.parse_args(argv)
    if args.command == "parse":
        inputs = json.loads(Path(args.inputs).read_text())
        pairs = json.loads(Path(args.pairs).read_text())
        empty = {"pairs": {name: {"records": {}} for name in pairs}}  # A parse reads no map.
        names = [name for name in pairs if name in takeover.REGISTERED_PAIRS or name == takeover.REHEARSAL_PAIR]
        made = (world_jobs(inputs, judged=False) + retry_jobs(inputs, {"runs": every_retry(inputs)}, judged=False)
                + pair_jobs(pairs, empty, names, judged=False))  # fmt: skip
        write_jobs([j for j in made if args.arms is None or j["arm"] in args.arms], args.out)
        parse_jobs(args.out, [int(c) for c in args.cpus.split(",")], src=args.src)
        lines = parse_report(args.out)
        print("\n".join(lines))
        verdicts = Counter(line.split(" ", 1)[0] for line in lines)
        print(dict(verdicts))
        return 1 if verdicts.get("UNEXPECTED") else 0
    if args.command == "registered":
        inputs = json.loads(Path(args.inputs).read_text())
        if args.retry_owed:
            jobs = retry_jobs(inputs, json.loads(Path(args.retry_owed).read_text()), judged=True)
        else:
            pairs, mapping = json.loads(Path(args.pairs).read_text()), json.loads(Path(args.map).read_text())
            jobs = world_jobs(inputs, judged=True) + pair_jobs(pairs, mapping, takeover.REGISTERED_PAIRS,
                                                               judged=True)  # fmt: skip
        jobs = [j for j in jobs if (j["arm"] == 6) == (args.phase == 2)]
        print(f"{len(jobs)} jobs in {write_jobs(jobs, args.out)}")
    elif args.command == "rehearsal":
        inputs = json.loads(Path(args.inputs_invented).read_text())
        pairs, mapping = json.loads(Path(args.pairs).read_text()), json.loads(Path(args.map).read_text())
        jobs = world_jobs(inputs, judged=False) + pair_jobs(pairs, mapping, [takeover.REHEARSAL_PAIR], judged=False)
        print(f"{len(jobs)} jobs in {write_jobs(jobs, args.out)}")
    elif args.command == "run":
        results = run_jobs(args.out, [int(c) for c in args.cpus.split(",")], src=args.src, arms=args.arms,
                           skip_arms=tuple(args.skip_arms))  # fmt: skip
        bad = [name for name, code in results if code != 0]
        print(f"{len(results)} jobs run; driver failures: {bad}")
        return 1 if bad else 0
    else:
        docs = export_jobs(args.out, args.folder, rehearsal=args.rehearsal)
        for arm, doc in sorted(docs.items()):
            print(f"table_arm{arm}.json: {len(doc['runs'])} runs, {len(doc['missing'])} missing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
