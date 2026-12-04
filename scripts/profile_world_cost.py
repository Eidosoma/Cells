"""D299 item 3's cost driver: one figure per process, its bitwise check against a twin, and the table.

The measurement plan is /mnt/workspaces/Cells/cost-plan-20261128/PLAN.md (sections 1.1, 1.5 and 2),
approved as D430 item 4. A figure is one fresh process. It runs one saved definition through the
scalar windowed runner (cells.execution.windows.run_windowed), or the plain runner
(cells.execution.runner.run) with --path run, and records the cost's parts as the plan's section 1.1
defines them:
- F, the fixed part: the process's age at entry here, the imports, the load and parse, the runner's
  preflight and every compile;
- m, the marginal part per simulated second: execute, the row checks, transfer and assembly, and the
  sink, in total and per window, with the windows the host decided (the guard band) apart.

Every window's accepted history is digested (sha256 of its times and every state field), so a timed
figure is compared bit for bit with its untimed twin, or with a longer run's prefix, before its cost
counts (`compare`). The CPUs' busy and steal fractions come from `wrap`, which runs the figure as its
child on one CPU and samples /proc/stat from another; `summary` applies the plan's void rules.

Engine models it runs: the ones each definition names, recorded in its figure's run.json.

  wrap     --out REC.jsonl --child-cpu N --wrap-cpu M --watch LIST [--quiet-busy F]
           [--quiet-seconds S] [--quiet-max S] [--require-quiet] -- CMD ...
  run      --definition DEF.json --out DIR [--digest SHA256] [--translate] [--preamble FILE]
           [--path windows|run] [--dt S] [--steps N | --end S] [--observe-every N]
           [--x2 on|off|as-is] [--cap C] [--row-checks device|host] [--window-steps W]
           [--save-rows] [--check MODULE:FUNC] [--label TEXT]
  compare  --figure DIR (--twin DIR [--prefix] | --twin-rows ROWS.npz) --out VERDICT.json
  summary  --figures DIR ... --out TABLE.json [--markdown TABLE.md]
  selftest [--scratch DIR]   (host only: planted quiet, monitor, digest, window and repeat faults)

A preamble is a Python file run before the parse (runpy). It may define context(), whose context
manager the parse and the run enter; its sha256 is recorded. Host only until `run` imports JAX.
"""

import argparse
import contextlib
import hashlib
import importlib
import json
import os
import platform
import resource
import runpy
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
TICK = os.sysconf("SC_CLK_TCK")
EMPTY_PATCH = hashlib.sha256(b"").hexdigest()
X2_ID = "cells.execution.step_doubled_energy@1"
ENVIRONMENT = (
    "JAX_PLATFORMS",
    "CUDA_VISIBLE_DEVICES",
    "JAX_ENABLE_X64",
    "JAX_ENABLE_COMPILATION_CACHE",
    "JAX_COMPILATION_CACHE_DIR",
    "XLA_FLAGS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "PYTHONPATH",
    "PYTHONDONTWRITEBYTECODE",
)
# The plan's void rules (section 2.2), fixed before any timing.
SIBLING_BUSY_MAX = 0.05
STEAL_MAX = 0.02
CPU_OVER_WALL_MIN = 0.98
WINDOW_IQR_MAX = 0.10  # m3_cost.py's validity rule, per run.
REPEAT_RANGE_MAX = 0.10  # Across repeats: above it, two more repeats.


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def sibling(cpu, count=None):
    """The other thread of a core: CPU n and n + half the count (n + 16 on this VM)."""
    half = (count or os.cpu_count()) // 2
    return cpu + half if cpu < half else cpu - half


# ------------------------------------------------------------------ wrap


def cpu_times(cpus):
    """{cpu: (total, idle + iowait, steal)} jiffies from /proc/stat."""
    out = {}
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("cpu") and line[3].isdigit():
                p = line.split()
                n = int(p[0][3:])
                if n in cpus:
                    v = [int(x) for x in p[1:9]]
                    out[n] = (sum(v), v[3] + v[4], v[7])
    return out


def fractions(a, b):
    res = {}
    for c in a:
        t = b[c][0] - a[c][0]
        res[str(c)] = dict(
            busy=round(1.0 - (b[c][1] - a[c][1]) / t, 4) if t else None,
            steal=round((b[c][2] - a[c][2]) / t, 4) if t else None,
        )
    return res


def proc_cpu_seconds(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / TICK  # utime, stime (fields 14 and 15).
    except (OSError, IndexError, ValueError):
        return None


def cmd_wrap(a, cmd):
    watch = sorted(int(c) for c in a.watch.split(","))
    os.sched_setaffinity(0, {a.wrap_cpu})
    lock = threading.Lock()
    with open(a.out, "w") as out:

        def emit(record):
            with lock:
                out.write(json.dumps(record) + "\n")
                out.flush()

        emit(dict(kind="start", utc=utc(), cmd=cmd, cwd=os.getcwd(), child_cpu=a.child_cpu,
                  wrap_cpu=a.wrap_cpu, watch=watch, driver_sha256=sha256_file(__file__),
                  uname=os.uname().release, environ={k: os.environ.get(k) for k in ENVIRONMENT}))  # fmt: skip
        window, began, met = [], time.monotonic(), False
        prev = cpu_times(set(watch))
        while time.monotonic() - began < a.quiet_max:
            time.sleep(1.0)
            cur = cpu_times(set(watch))
            window = (window + [fractions(prev, cur)])[-a.quiet_seconds :]
            prev = cur
            if len(window) == a.quiet_seconds and all(
                all(s[str(c)]["busy"] is not None for s in window)
                and sum(s[str(c)]["busy"] for s in window) / len(window) <= a.quiet_busy
                for c in watch
            ):
                met = True
                break
        emit(dict(kind="quiet", met=met, waited_s=round(time.monotonic() - began, 1),
                  busy=a.quiet_busy, seconds=a.quiet_seconds))  # fmt: skip
        if getattr(a, "require_quiet", False) and not met:
            emit(dict(kind="end", utc=utc(), exit=2, wall_s=0.0, child_cpu_s=0.0,
                      cpu_over_wall=None, max_rss_kib=0, reason="quiet gate not met"))  # fmt: skip
            print("end", 2, "quiet gate not met", flush=True)
            return 2
        t0 = time.monotonic()
        child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 bufsize=1, preexec_fn=lambda: os.sched_setaffinity(0, {a.child_cpu}))  # fmt: skip
        samples, stop = [], threading.Event()

        def sampler():
            p = cpu_times(set(watch))
            while not stop.wait(1.0):
                c = cpu_times(set(watch))
                f = fractions(p, c)
                p = c
                samples.append(f)
                emit(dict(kind="sample", t=round(time.monotonic() - t0, 2), cpu=f))

        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        for line in child.stdout:
            line = line.rstrip("\n")
            rec = dict(kind="line", utc=utc(), t=round(time.monotonic() - t0, 2),
                       child_cpu_s=proc_cpu_seconds(child.pid), line=line)  # fmt: skip
            emit(rec)
            print(rec["utc"], rec["t"], rec["child_cpu_s"], line, flush=True)
        code = child.wait()
        wall = time.monotonic() - t0
        stop.set()
        th.join()
        ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = ru.ru_utime + ru.ru_stime
        emit(dict(kind="end", utc=utc(), exit=code, wall_s=round(wall, 3), child_cpu_s=round(cpu, 3),
                  cpu_over_wall=round(cpu / wall, 4) if wall else None, max_rss_kib=ru.ru_maxrss))  # fmt: skip
        print("end", code, round(wall, 1), round(cpu, 1), flush=True)
        return code


# ------------------------------------------------------------------ run


def process_age_seconds():
    """Seconds since this process started (/proc/self/stat's start time against /proc/uptime)."""
    with open("/proc/self/stat") as f:
        start_ticks = int(f.read().rsplit(")", 1)[1].split()[19])
    with open("/proc/uptime") as f:
        uptime = float(f.read().split()[0])
    return uptime - start_ticks / TICK


def source():
    """The tree this process runs: an execution snapshot's SNAPSHOT.json, or the checkout's HEAD."""
    snapshot = ROOT / "SNAPSHOT.json"
    if snapshot.is_file():
        doc = json.loads(snapshot.read_text())
        return dict(kind="execution_snapshot", snapshot=str(ROOT),
                    git_revision=doc.get("git_revision"), patch_sha256=doc.get("patch_sha256"),
                    clean=doc.get("patch_sha256") == EMPTY_PATCH)  # fmt: skip

    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                              check=True).stdout.strip()  # fmt: skip

    return dict(kind="checkout", git_revision=git("rev-parse", "HEAD"),
                clean=git("status", "--porcelain", "--untracked-files=no") == "")  # fmt: skip


def environment():
    import jax
    import jaxlib
    import numpy as np

    from cells.execution import blas_threads

    try:
        cpu_model = next(line.split(":", 1)[1].strip() for line in
                         Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))  # fmt: skip
    except (OSError, StopIteration):
        cpu_model = None
    return dict(jax=jax.__version__, jaxlib=getattr(jaxlib, "__version__", None), numpy=np.__version__,
                python=platform.python_version(), python_executable=sys.executable,
                device=str(jax.devices()[0]), precision="float64" if jax.config.read("jax_enable_x64")
                else "float32", blas=blas_threads.libraries(), cpu_model=cpu_model,
                affinity=sorted(os.sched_getaffinity(0)),
                environ={k: os.environ.get(k) for k in ENVIRONMENT})  # fmt: skip


def models(raw):
    """The engine models a definition names: the model, its inner model, operators, solvers, X2."""
    model, execution = raw.get("model", {}), raw.get("execution", {})
    return dict(model=model.get("id"), inner_model=model.get("inner_model"),
                operators=[o.get("law") for o in model.get("operators", [])],
                solver=execution.get("solver"), field_solver=execution.get("field_solver"),
                energy_check=execution.get("energy_check"),
                fine_windows=execution.get("fine_windows"))  # fmt: skip


def scalar_items(mapping):
    out = {}
    for k, v in (mapping or {}).items():
        try:
            if hasattr(v, "shape") and getattr(v, "shape", ()) != ():
                continue
            out[k] = float(v)
        except (TypeError, ValueError):
            continue
    return out


class Sink:
    """The windowed run's sink: each window's digest, timings and row-check outcome, one line printed
    per window (the wrap's timestamps), and the full state at the observation rows (kept first)."""

    def __init__(self, wanted, keep_rows, started):
        import numpy as np

        self.np = np
        self.wanted = np.asarray(sorted(set(float(t) for t in wanted)))
        self.keep_rows = keep_rows
        self.started = started
        self.windows, self.rows, self.fields, self.obs = [], {}, None, {}
        self.digest_seconds = 0.0

    def __call__(self, window):
        np = self.np
        now = perf_counter()
        d0 = perf_counter()
        times = np.asarray(window.times, dtype=np.float64)
        h = hashlib.sha256(times.tobytes())
        for v in window.history:
            h.update(np.ascontiguousarray(np.asarray(v)).tobytes())
        digest = h.hexdigest()
        self.digest_seconds += perf_counter() - d0
        rec = dict(i=len(self.windows), t=round(now - self.started, 4), steps=int(len(times) - 1),
                   t_end=float(times[-1]), digest=digest,
                   timings={k: float(v) for k, v in window.timings.items()})  # fmt: skip
        outcome = getattr(window, "row_checks", None)
        if outcome is not None:
            rec["decided_by"] = getattr(outcome, "decided_by", None)
            rec["handed_back"] = getattr(outcome, "handed_back", None)
            ratios = getattr(outcome, "ratios", {}) or {}
            rec["max_ratio"] = max((float(v) for v in ratios.values()), default=None)
        self.windows.append(rec)
        print(f"window {rec['i']} t={rec['t']} steps={rec['steps']}", flush=True)
        if self.keep_rows:
            if self.fields is None:
                self.fields = type(window.history)._fields
            for i in np.flatnonzero(np.isin(times, self.wanted)):
                t = float(times[i])
                if t not in self.rows:
                    self.rows[t] = tuple(
                        np.array(np.asarray(v)[i], copy=True) for v in window.history
                    )
            # The engine's own observations at the observation rows (the model's observe_history:
            # amounts, membrane voltages, fluxes), first occurrence kept.
            obs = getattr(window, "observations", None)
            fields = vars(obs) if obs is not None and hasattr(obs, "__dict__") else {}
            otimes = np.asarray(fields.get("times", ()), dtype=np.float64)
            for j, t in enumerate(otimes):
                if float(t) not in self.obs:
                    self.obs[float(t)] = {k: np.array(np.asarray(v)[j], copy=True) for k, v in fields.items()
                                          if k != "times" and np.ndim(v) >= 1 and len(v) == len(otimes)}  # fmt: skip

    def stacked(self):
        np = self.np
        times = np.asarray(sorted(self.rows))
        columns = list(zip(*(self.rows[t] for t in times), strict=True)) if len(times) else []
        return times, {k: np.stack(v) for k, v in zip(self.fields or (), columns, strict=True)}


def modify(raw, a):
    """The figure's changes to the saved definition: dt, the horizon, observations and X2."""
    changes = {}
    execution, experiment = raw["execution"], raw["experiment"]
    if a.dt is not None:
        execution["dt"] = a.dt
        changes["dt"] = a.dt
    dt = float(execution["dt"])
    if a.steps is not None:
        end = dt * a.steps
        obs = [0.0, end]
        if a.observe_every:
            obs = sorted({dt * k for k in range(0, a.steps + 1, a.observe_every)} | {end})
        experiment.update(end_time=end, observation_times=obs)
        execution["max_steps"] = a.steps + 8
        changes.update(steps=a.steps, end_time=end, observations=len(obs))
    elif a.end is not None:
        experiment["end_time"] = a.end
        experiment["observation_times"] = [t for t in experiment["observation_times"] if t <= a.end]
        if experiment["observation_times"][-1] != a.end:
            experiment["observation_times"].append(a.end)
        changes.update(end_time=a.end, observations=len(experiment["observation_times"]))
    if a.x2 == "on":
        execution["energy_check"] = dict(check=X2_ID, integration_error_cap=a.cap)
        changes["energy_check"] = execution["energy_check"]
    elif a.x2 == "off":
        if execution.pop("energy_check", None) is not None:
            changes["energy_check"] = None
    return changes


def account_cost(
    path,
    timings,
    *,
    age,
    import_s,
    load_s,
    parse_s,
    driver_digest_s,
    run_s,
    end_to_end_s,
    steps,
    simulated,
):
    """Split a run's timings into fixed/marginal parts without double-counting device row checks.

    In cells.execution.runner._segment, device_row_check_seconds runs from launch to summary
    completion, overlapping host_transfer_and_assembly_seconds and sitting inside
    analysis_seconds (the wait for checks.outcome). So window_analysis_seconds already includes
    the device row-check wait; window_device_row_check_seconds is kept as a separate diagnostic
    field (device_row_check_s) in parts and NOT added again to checks_s or marginal_s.
    """
    if path == "windows":
        compile_s = timings.get("window_compile_or_cache_seconds", 0.0)
        execute_s = timings.get("window_execute_seconds", 0.0)
        checks_s = timings.get("window_analysis_seconds", 0.0)
        device_row_check_s = timings.get("window_device_row_check_seconds", 0.0)
        transfer_s = timings.get("window_host_transfer_and_assembly_seconds", 0.0)
        preflight_s = timings.get("preflight_seconds", 0.0)
        sink_s = timings.get("sink_seconds", 0.0)
    else:
        compile_s = timings.get("compile_or_cache_seconds", 0.0)
        execute_s = timings.get("execute_seconds", 0.0)
        checks_s = timings.get("analysis_seconds", 0.0)
        device_row_check_s = timings.get("device_row_check_seconds", 0.0)
        transfer_s = timings.get("host_transfer_and_assembly_seconds", 0.0)
        preflight_s = timings.get("preparation_seconds", 0.0)
        sink_s = 0.0
    fixed = age + import_s + load_s + parse_s + preflight_s + compile_s
    marginal = execute_s + checks_s + transfer_s + sink_s
    parts = dict(
        process_age_at_entry_s=age,
        import_s=import_s,
        load_s=load_s,
        parse_s=parse_s,
        preflight_s=preflight_s,
        compile_s=compile_s,
        execute_s=execute_s,
        checks_s=checks_s,
        device_row_check_s=device_row_check_s,
        transfer_s=transfer_s,
        sink_s=sink_s,
        driver_digest_s=driver_digest_s,
        run_s=run_s,
        end_to_end_s=end_to_end_s,
    )
    cost = dict(
        fixed_s=fixed,
        marginal_s=marginal,
        marginal_s_per_simulated_s=marginal / simulated if simulated else None,
        execute_ms_per_step=1e3 * execute_s / steps if steps else None,
        marginal_ms_per_step=1e3 * marginal / steps if steps else None,
    )
    return parts, cost


def cmd_run(a):
    entry = perf_counter()
    age = process_age_seconds()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    print("phase entry", flush=True)
    t0 = perf_counter()
    import jax

    jax.config.update("jax_enable_x64", True)
    import numpy as np

    from cells.definitions.specs import digest as spec_digest
    from cells.definitions.specs import parse_spec
    from cells.execution.runner import run
    from cells.execution.windows import WindowPolicy, run_windowed

    import_s = perf_counter() - t0
    t1 = perf_counter()
    definition_sha = sha256_file(a.definition)
    if a.digest and definition_sha != a.digest:
        raise SystemExit(f"definition digest {definition_sha} is not the expected {a.digest}")
    raw = json.loads(Path(a.definition).read_text())
    if a.translate:
        from validation import id_table

        raw = id_table.translate(raw)
    changes = modify(raw, a)
    load_s = perf_counter() - t1
    record = dict(kind="cost-figure", label=a.label, argv=[sys.executable, *sys.argv],
                  cwd=os.getcwd(), started_utc=utc(), source=source(),
                  definition=dict(path=str(Path(a.definition).resolve()), sha256=definition_sha,
                                  translated=bool(a.translate)), changes=changes,
                  models=models(raw), path=a.path, row_checks=a.row_checks,
                  window_steps=a.window_steps)  # fmt: skip
    context = contextlib.nullcontext()
    if a.preamble:
        record["preamble"] = dict(
            path=str(Path(a.preamble).resolve()), sha256=sha256_file(a.preamble)
        )
        namespace = runpy.run_path(a.preamble)
        if "context" in namespace:
            context = namespace["context"]()
    sink = Sink(
        raw["experiment"]["observation_times"], a.save_rows or bool(a.check), perf_counter()
    )
    status, error, result = "complete", None, None
    with context:
        t2 = perf_counter()
        spec = parse_spec(raw)
        parse_s = perf_counter() - t2
        record["spec_digest"] = spec_digest(spec.to_dict())
        dt, end = float(spec.execution.dt), float(spec.experiment.end_time)
        print("phase run-start", flush=True)
        t3 = perf_counter()
        sink.started = t3
        try:
            if a.path == "windows":
                policy = WindowPolicy(window_steps=a.window_steps, recording="observations",
                                      row_checks=a.row_checks)  # fmt: skip
                result = run_windowed(spec, policy, sink=sink)
            else:
                result = run(spec)
        except Exception as exc:  # noqa: BLE001  A refusal is the figure's result, recorded.
            status, error = "refused", f"{type(exc).__name__}: {str(exc)[:2000]}"
        run_s = perf_counter() - t3
        print(f"phase run-end status={status}", flush=True)
        checks = None
        if result is not None and a.check:
            module, _, name = a.check.partition(":")
            func = getattr(importlib.import_module(module), name)
            if a.path == "run":
                target = result
            else:
                from types import SimpleNamespace

                times, rows = sink.stacked()
                target = SimpleNamespace(times=times, history=SimpleNamespace(**rows))
            found = func(raw, spec, target)
            checks = {k: float(v) for k, v in found.items() if np.ndim(v) == 0}
    timings = {k: float(v) for k, v in (result.timings.items() if result is not None else ())}
    if result is not None:
        resources = json.loads(json.dumps(getattr(result, "resources", {}), default=str))
        diagnostics = scalar_items(result.diagnostics)
        final_state = result.final.state
        h = hashlib.sha256()
        for v in final_state:
            h.update(np.ascontiguousarray(np.asarray(v)).tobytes())
        final_digest, final_time = h.hexdigest(), float(result.final.time)
        steps = int(resources.get("executed_steps", round((final_time - 0.0) / dt)))
    else:
        resources, diagnostics, final_digest, final_time, steps = {}, {}, None, None, None
    if sink.windows:
        (out / "windows.jsonl").write_text("".join(json.dumps(w) + "\n" for w in sink.windows))
    if a.save_rows and sink.rows:
        times, rows = sink.stacked()
        np.savez_compressed(out / "rows.npz", times=times, **rows)
    if a.save_rows and sink.obs:
        otimes = sorted(sink.obs)
        names = sorted(set.intersection(*(set(sink.obs[t]) for t in otimes)))
        np.savez_compressed(out / "observations.npz", times=np.asarray(otimes),
                            **{k: np.stack([sink.obs[t][k] for t in otimes]) for k in names})  # fmt: skip
    own = resource.getrusage(resource.RUSAGE_SELF)
    simulated = (final_time - 0.0) if final_time is not None else None
    wall_since_entry = perf_counter() - entry
    parts, cost = account_cost(
        a.path,
        timings,
        age=age,
        import_s=import_s,
        load_s=load_s,
        parse_s=parse_s,
        driver_digest_s=sink.digest_seconds,
        run_s=run_s,
        end_to_end_s=age + wall_since_entry,
        steps=steps,
        simulated=simulated,
    )
    record.update(
        status=status, error=error, dt=dt, end_time=end, steps=steps, simulated_s=simulated,
        final_time=final_time, final_digest=final_digest, windows=len(sink.windows),
        timings=timings, resources=resources, diagnostics=diagnostics, checks=checks,
        parts=parts, cost=cost, own_cpu_s=own.ru_utime + own.ru_stime,
        wall_since_entry_s=wall_since_entry, peak_rss_mib=own.ru_maxrss / 1024,
        finished_utc=utc(), environment=environment(),
    )  # fmt: skip
    (out / "run.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    print(json.dumps(dict(label=a.label, status=status, steps=steps,
                          compile_s=round(parts["compile_s"], 2),
                          execute_ms_per_step=record["cost"]["execute_ms_per_step"])), flush=True)  # fmt: skip
    return 0 if status == "complete" else 3


# ------------------------------------------------------------------ compare


def read_windows(folder):
    path = Path(folder) / "windows.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def cmd_compare(a):
    mine = json.loads((Path(a.figure) / "run.json").read_text())
    verdict = dict(figure=str(a.figure), compared=[])
    equal = True
    if a.twin:
        theirs = json.loads((Path(a.twin) / "run.json").read_text())
        w1, w2 = read_windows(a.figure), read_windows(a.twin)
        n = len(w1)
        if a.prefix:
            same = n <= len(w2) and all(x["digest"] == y["digest"] and x["steps"] == y["steps"]
                                        for x, y in zip(w1, w2[:n], strict=True))  # fmt: skip
        else:
            same = n == len(w2) and all(
                x["digest"] == y["digest"] for x, y in zip(w1, w2, strict=True)
            )
            same = same and mine.get("final_digest") == theirs.get("final_digest")
        first = next(
            (i for i, (x, y) in enumerate(zip(w1, w2, strict=False)) if x["digest"] != y["digest"]),
            None,
        )
        verdict.update(twin=str(a.twin), prefix=bool(a.prefix), windows=n, twin_windows=len(w2),
                       windows_equal=bool(same), first_difference=first)  # fmt: skip
        verdict["compared"].append("windows")
        equal = equal and same
    if a.twin_rows:
        import numpy as np

        mine_rows = np.load(Path(a.figure) / "rows.npz")
        ref = np.load(a.twin_rows)
        t1, t2 = mine_rows["times"], ref["times"]
        common = np.intersect1d(t1, t2)
        i1, i2 = np.searchsorted(t1, common), np.searchsorted(t2, common)
        fields = [k for k in mine_rows.files if k != "times" and k in ref.files]
        differ = [k for k in fields if mine_rows[k][i1].tobytes() != ref[k][i2].tobytes()]
        verdict.update(twin_rows=str(a.twin_rows), common_rows=int(len(common)), fields=len(fields),
                       differing_fields=differ, rows_equal=not differ and len(common) > 0)  # fmt: skip
        verdict["compared"].append("rows")
        equal = equal and verdict["rows_equal"]
    verdict["equal"] = bool(equal and verdict["compared"])
    verdict["void"] = not verdict["equal"]
    Path(a.out).write_text(json.dumps(verdict, indent=1) + "\n")
    print(json.dumps(verdict))
    return 0 if verdict["equal"] else 1


# ------------------------------------------------------------------ summary


def wrap_facts(folder):
    """From the figure's wrap.jsonl: its quiet wait, the child's CPU over wall, and each watched
    CPU's mean busy and steal over the run (from the 'phase run-start' line to 'phase run-end')."""
    path = Path(folder) / "wrap.jsonl"
    if not path.is_file():
        return None
    recs = [json.loads(line) for line in path.read_text().splitlines()]
    start = next(r for r in recs if r["kind"] == "start")
    lines = [r for r in recs if r["kind"] == "line"]
    t_start = next((r["t"] for r in lines if r["line"].startswith("phase run-start")), 0.0)
    t_end = next((r["t"] for r in lines if r["line"].startswith("phase run-end")), float("inf"))
    samples = [r for r in recs if r["kind"] == "sample" and t_start <= r["t"] <= t_end + 1.0]
    end = next((r for r in recs if r["kind"] == "end"), {})
    quiet = next((r for r in recs if r["kind"] == "quiet"), {})
    watched = {}
    for c in start["watch"]:
        key = str(c)
        b = [s["cpu"][key]["busy"] for s in samples
             if key in s["cpu"] and s["cpu"][key].get("busy") is not None]  # fmt: skip
        st = [s["cpu"][key]["steal"] for s in samples
              if key in s["cpu"] and s["cpu"][key].get("steal") is not None]  # fmt: skip
        watched[key] = dict(mean_busy=round(sum(b) / len(b), 4) if b else None,
                            max_busy=max(b) if b else None,
                            mean_steal=round(sum(st) / len(st), 4) if st else None)  # fmt: skip
    return dict(child_cpu=start["child_cpu"], quiet_met=quiet.get("met"),
                cpu_over_wall=end.get("cpu_over_wall"), exit=end.get("exit"), watched=watched,
                run_span_s=(t_end - t_start) if t_end != float("inf") else None)  # fmt: skip


def figure_row(folder):
    folder = Path(folder)
    run = json.loads((folder / "run.json").read_text())
    facts = wrap_facts(folder)
    verdict_path = folder / "verdict.json"
    verdict = json.loads(verdict_path.read_text()) if verdict_path.is_file() else None
    void = []
    if facts is None:
        void.append("no wrap record")
    else:
        if facts["quiet_met"] is not True:
            void.append("quiet gate not met")
        if type(facts["exit"]) is bool or facts["exit"] != 0:
            void.append(f"wrap exit {facts['exit']}")
        child = facts["child_cpu"]
        sib_cpu = sibling(child)
        sib = facts["watched"].get(str(sib_cpu), {})
        own = facts["watched"].get(str(child), {})
        if sib.get("mean_busy") is None:
            void.append(f"missing sibling {sib_cpu} monitor")
        elif sib["mean_busy"] > SIBLING_BUSY_MAX:
            void.append(f"sibling {sib_cpu} busy {sib['mean_busy']}")
        if own.get("mean_steal") is None:
            void.append(f"missing cpu {child} steal monitor")
        elif own["mean_steal"] > STEAL_MAX:
            void.append(f"steal {own['mean_steal']}")
        if facts["cpu_over_wall"] is None:
            void.append("missing cpu/wall monitor")
        elif facts["cpu_over_wall"] < CPU_OVER_WALL_MIN:
            void.append(f"cpu/wall {facts['cpu_over_wall']}")
    if verdict is None:
        void.append("no twin verdict")
    elif not verdict.get("equal"):
        void.append("rows differ from the twin")
    windows = read_windows(folder)
    steady = [w["timings"].get("execute_seconds", 0.0) / w["steps"] for w in windows[1:]
              if w["steps"] and w.get("decided_by", "device") != "host"]  # fmt: skip
    host = [w for w in windows if w.get("decided_by") == "host"]
    per_window = None
    if len(steady) >= 4:
        q = statistics.quantiles(steady, n=4)
        median = statistics.median(steady)
        per_window = dict(windows=len(steady), median_ms=1e3 * median,
                          iqr_over_median=(q[2] - q[0]) / median if median else None)  # fmt: skip
    return dict(folder=str(folder), label=run.get("label"), status=run.get("status"),
                error=run.get("error"), steps=run.get("steps"), simulated_s=run.get("simulated_s"),
                parts=run.get("parts"), cost=run.get("cost"), checks=run.get("checks"),
                energy_check=(run.get("resources") or {}).get("energy_check"),
                row_check_report=(run.get("resources") or {}).get("row_checks"),
                host_decided_windows=len(host), windows=len(windows), per_window=per_window,
                peak_rss_mib=run.get("peak_rss_mib"), wrap=facts, verdict=verdict, void=void,
                source=run.get("source"))  # fmt: skip


def spread(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    median = statistics.median(values)
    return dict(median=median, min=min(values), max=max(values), n=len(values),
                range_over_median=(max(values) - min(values)) / median if median else None)  # fmt: skip


def cmd_summary(a):
    rows = [figure_row(f) for f in a.figures]
    groups = {}
    for r in rows:
        groups.setdefault(r["label"], []).append(r)
    table = []
    for label, members in groups.items():
        valid = [m for m in members if not m["void"] and m["status"] == "complete"]
        entry = dict(label=label, figures=len(members), valid=len(valid),
                     void=[(m["folder"], m["void"]) for m in members if m["void"]],
                     refused=[(m["folder"], m["error"]) for m in members if m["status"] != "complete"])  # fmt: skip
        for key, getter in (
            ("compile_s", lambda m: m["parts"]["compile_s"]),
            ("fixed_s", lambda m: m["cost"]["fixed_s"]),
            ("execute_ms_per_step", lambda m: m["cost"]["execute_ms_per_step"]),
            ("marginal_ms_per_step", lambda m: m["cost"]["marginal_ms_per_step"]),
            ("s_per_simulated_s", lambda m: m["cost"]["marginal_s_per_simulated_s"]),
            ("end_to_end_s", lambda m: m["parts"]["end_to_end_s"]),
            ("window_median_ms", lambda m: (m["per_window"] or {}).get("median_ms")),
            ("peak_rss_mib", lambda m: m["peak_rss_mib"]),
        ):
            entry[key] = spread([getter(m) for m in valid])
        entry["window_iqr_over_median_max"] = max(
            ((m["per_window"] or {}).get("iqr_over_median") or 0.0 for m in valid), default=None
        )
        entry["window_valid"] = (entry["window_iqr_over_median_max"] is None
                                 or entry["window_iqr_over_median_max"] <= WINDOW_IQR_MAX)  # fmt: skip
        s = entry["marginal_ms_per_step"]
        entry["repeats_valid"] = (
            s is None
            or s["range_over_median"] is None
            or (s["range_over_median"] <= REPEAT_RANGE_MAX)
        )
        entry["host_decided_windows"] = [m["host_decided_windows"] for m in valid]
        table.append(entry)
    doc = dict(kind="cost-table", made_utc=utc(), rules=dict(
        sibling_busy_max=SIBLING_BUSY_MAX, steal_max=STEAL_MAX, cpu_over_wall_min=CPU_OVER_WALL_MIN,
        window_iqr_max=WINDOW_IQR_MAX, repeat_range_max=REPEAT_RANGE_MAX), table=table, figures=rows)  # fmt: skip
    Path(a.out).write_text(json.dumps(doc, indent=1, default=str) + "\n")
    if a.markdown:

        def cell(s, scale=1.0, digits=3):
            if not s:
                return "-"
            return (f"{s['median'] * scale:.{digits}g} ({s['min'] * scale:.{digits}g}-"
                    f"{s['max'] * scale:.{digits}g})")  # fmt: skip

        def valid_cell(count, ok):
            return "-" if not count else ("yes" if ok else "no")

        lines = ["| Figure | Valid/all | Compile s | Fixed s | Execute ms/step | Marginal ms/step | "
                 "s per simulated s | Host-decided windows | Window valid | Repeats valid |",
                 "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]  # fmt: skip
        for e in table:
            lines.append(f"| {e['label']} | {e['valid']}/{e['figures']} | {cell(e['compile_s'])} | "
                         f"{cell(e['fixed_s'])} | {cell(e['execute_ms_per_step'])} | "
                         f"{cell(e['marginal_ms_per_step'])} | {cell(e['s_per_simulated_s'])} | "
                         f"{e['host_decided_windows']} | {valid_cell(e['valid'], e['window_valid'])} | "
                         f"{valid_cell(e['valid'], e['repeats_valid'])} |")  # fmt: skip
        Path(a.markdown).write_text("\n".join(lines) + "\n")
    print(json.dumps([dict(label=e["label"], valid=e["valid"], figures=e["figures"],
                           window_valid=e["window_valid"], repeats_valid=e["repeats_valid"])
                      for e in table]))  # fmt: skip
    return 0


# ------------------------------------------------------------------ selftest


def cmd_selftest(a):
    """Host only, no engine: invented figures and their twins verifying clean admission, planted
    timing/monitor/quiet/exit/digest voids, wrap --require-quiet refusal, and summary JSON +
    Markdown surfacing of failed window_valid and repeats_valid. Prints its seconds (D224)."""
    import tempfile

    began = perf_counter()
    root = Path(tempfile.mkdtemp(prefix="profile-world-cost-selftest-", dir=a.scratch))
    sib_cpu = sibling(4)

    def figure(
        name,
        *,
        label="selftest",
        sibling_busy=0.0,
        steal=0.0,
        digest="d2",
        quiet_met=True,
        exit_code=0,
        cpu_over_wall=0.998,
        watch=None,
        window_exec=None,
        marginal_ms=1.2,
    ):
        f = root / name
        f.mkdir()
        execs = window_exec or [0.004 * (1 + 0.01 * i) for i in range(6)]
        windows = [dict(i=i, t=float(i), steps=4, t_end=4.0 * (i + 1), digest=digest if i == 2 else f"d{i}",
                        timings=dict(execute_seconds=execs[i]), decided_by="device")
                   for i in range(len(execs))]  # fmt: skip
        (f / "windows.jsonl").write_text("".join(json.dumps(w) + "\n" for w in windows))
        run = dict(label=label, status="complete", steps=24, simulated_s=24.0, final_digest="x",
                   parts=dict(compile_s=1.0, end_to_end_s=2.0), peak_rss_mib=1.0, checks=None,
                   cost=dict(fixed_s=1.0, execute_ms_per_step=1.0, marginal_ms_per_step=marginal_ms,
                             marginal_s_per_simulated_s=marginal_ms / 1e3), resources={})  # fmt: skip
        (f / "run.json").write_text(json.dumps(run))
        watched = [4, 5, sib_cpu, sib_cpu + 1] if watch is None else list(watch)
        recs = [dict(kind="start", watch=watched, child_cpu=4), dict(kind="quiet", met=quiet_met),
                dict(kind="line", t=0.0, line="phase run-start"),
                *[dict(kind="sample", t=float(t),
                       cpu={str(c): dict(busy=sibling_busy if c == sib_cpu else 0.0,
                                         steal=steal if c == 4 else 0.0) for c in watched})
                  for t in range(1, 5)],
                dict(kind="line", t=5.0, line="phase run-end status=complete"),
                dict(kind="end", exit=exit_code, wall_s=5.0, child_cpu_s=4.99,
                     cpu_over_wall=cpu_over_wall)]  # fmt: skip
        (f / "wrap.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        return f

    twin = figure("twin")
    cases = dict(
        clean=figure("clean", label="clean"),
        busy=figure("busy", sibling_busy=0.2),
        changed=figure("changed", digest="planted"),
        unquiet=figure("unquiet", label="void_only", quiet_met=False),
        nonzero_exit=figure("nonzero_exit", exit_code=1),
        missing_sibling=figure("missing_sibling", watch=[4, 5]),
        missing_steal=figure("missing_steal", steal=None),
        missing_cpu_over_wall=figure("missing_cpu_over_wall", cpu_over_wall=None),
    )
    outcomes = {}
    for name, f in cases.items():
        ns = argparse.Namespace(figure=str(f), twin=str(twin), prefix=True, twin_rows=None,
                                out=str(f / "verdict.json"))  # fmt: skip
        cmd_compare(ns)
        outcomes[name] = figure_row(f)["void"]

    # Planted wrap --require-quiet refusal: quiet_max=0 guarantees met=False without sleeping.
    sentinel = root / "should_not_exist"
    wrap_log = root / "require_quiet.jsonl"
    saved_affinity = os.sched_getaffinity(0)
    cur_cpu = min(saved_affinity)
    try:
        wrap_rc = cmd_wrap(
            argparse.Namespace(
                out=str(wrap_log),
                child_cpu=cur_cpu,
                wrap_cpu=cur_cpu,
                watch=f"{cur_cpu},{sibling(cur_cpu)}",
                quiet_busy=0.02,
                quiet_seconds=1,
                quiet_max=0,
                require_quiet=True,
            ),
            [
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(sentinel)!r}).write_text('ran')",
            ],
        )
    finally:
        os.sched_setaffinity(0, saved_affinity)
    wrap_recs = [json.loads(line) for line in wrap_log.read_text().splitlines()]
    wrap_quiet_refused = (
        wrap_rc != 0
        and not sentinel.exists()
        and any(r["kind"] == "quiet" and r["met"] is False for r in wrap_recs)
    )

    # Planted summary window_valid and repeats_valid violations surfaced in both JSON and Markdown.
    bad_win = figure("bad_win", label="bad_window",
                     window_exec=[0.004, 0.004, 0.008, 0.008, 0.004, 0.008])  # fmt: skip
    bad_rep_a = figure("bad_rep_a", label="bad_repeats", marginal_ms=1.0)
    bad_rep_b = figure("bad_rep_b", label="bad_repeats", marginal_ms=1.5)
    for f in (bad_win, bad_rep_a, bad_rep_b):
        cmd_compare(argparse.Namespace(figure=str(f), twin=str(twin), prefix=True, twin_rows=None,
                                       out=str(f / "verdict.json")))  # fmt: skip
    table_json, table_md = root / "TABLE.json", root / "TABLES.md"
    cmd_summary(argparse.Namespace(
        figures=[str(cases["clean"]), str(bad_win), str(bad_rep_a), str(bad_rep_b), str(cases["unquiet"])],
        out=str(table_json), markdown=str(table_md),
    ))  # fmt: skip
    table_by_label = {e["label"]: e for e in json.loads(table_json.read_text())["table"]}
    md_lines = table_md.read_text().splitlines()
    md_by_label = {
        line.split("|")[1].strip(): line for line in md_lines[2:] if line.startswith("|")
    }
    summary_ok = (
        "| Window valid | Repeats valid |" in md_lines[0]
        and table_by_label["clean"]["window_valid"] is True
        and table_by_label["clean"]["repeats_valid"] is True
        and md_by_label["clean"].endswith("| yes | yes |")
        and table_by_label["bad_window"]["window_valid"] is False
        and table_by_label["bad_window"]["repeats_valid"] is True
        and md_by_label["bad_window"].endswith("| no | yes |")
        and table_by_label["bad_repeats"]["window_valid"] is True
        and table_by_label["bad_repeats"]["repeats_valid"] is False
        and md_by_label["bad_repeats"].endswith("| yes | no |")
        and table_by_label["void_only"]["valid"] == 0
        and md_by_label["void_only"].endswith("| - | - |")
    )

    # Regression: window_device_row_check_seconds sits inside window_analysis_seconds in
    # runner.py and must NOT be double-counted into checks_s / marginal_s.
    dev_parts, dev_cost = account_cost(
        "windows",
        dict(
            window_compile_or_cache_seconds=39.44,
            window_execute_seconds=78.19,
            window_analysis_seconds=41.88,
            window_device_row_check_seconds=31.85,
            window_host_transfer_and_assembly_seconds=0.04,
            preflight_seconds=0.88,
            sink_seconds=0.19,
        ),
        age=0.06,
        import_s=0.78,
        load_s=0.01,
        parse_s=1.16,
        driver_digest_s=0.18,
        run_s=164.73,
        end_to_end_s=167.34,
        steps=16384,
        simulated=0.229376,
    )
    run_parts, run_cost = account_cost(
        "run",
        dict(
            compile_or_cache_seconds=10.0,
            execute_seconds=5.0,
            analysis_seconds=1.5,
            host_transfer_and_assembly_seconds=0.1,
            preparation_seconds=0.2,
        ),
        age=0.05,
        import_s=0.5,
        load_s=0.01,
        parse_s=0.2,
        driver_digest_s=0.0,
        run_s=17.0,
        end_to_end_s=18.0,
        steps=100,
        simulated=1.0,
    )
    device_row_check_accounting_ok = (
        dev_parts["checks_s"] == 41.88
        and dev_parts["device_row_check_s"] == 31.85
        and abs(dev_cost["marginal_s"] - (78.19 + 41.88 + 0.04 + 0.19)) < 1e-12
        and dev_cost["fixed_s"] + dev_cost["marginal_s"] <= dev_parts["end_to_end_s"]
        and run_parts["device_row_check_s"] == 0.0
        and run_cost["fixed_s"] + run_cost["marginal_s"] <= run_parts["end_to_end_s"]
    )

    ok = (
        not outcomes["clean"]
        and any("sibling" in v and "busy" in v for v in outcomes["busy"])
        and any("twin" in v for v in outcomes["changed"])
        and "quiet gate not met" in outcomes["unquiet"]
        and "wrap exit 1" in outcomes["nonzero_exit"]
        and f"missing sibling {sib_cpu} monitor" in outcomes["missing_sibling"]
        and "missing cpu 4 steal monitor" in outcomes["missing_steal"]
        and "missing cpu/wall monitor" in outcomes["missing_cpu_over_wall"]
        and wrap_quiet_refused
        and summary_ok
        and device_row_check_accounting_ok
    )
    seconds = perf_counter() - began
    print(json.dumps(dict(selftest="passed" if ok else "FAILED", outcomes=outcomes,
                          wrap_quiet_refused=wrap_quiet_refused, summary_ok=summary_ok,
                          device_row_check_accounting_ok=device_row_check_accounting_ok,
                          seconds=round(seconds, 3))))  # fmt: skip
    return 0 if ok else 1


# ------------------------------------------------------------------ main


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = []
    if "--" in argv:
        split = argv.index("--")
        argv, cmd = argv[:split], argv[split + 1 :]
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    w = sub.add_parser("wrap")
    w.add_argument("--out", required=True)
    w.add_argument("--child-cpu", type=int, required=True)
    w.add_argument("--wrap-cpu", type=int, required=True)
    w.add_argument("--watch", required=True)
    w.add_argument("--quiet-busy", type=float, default=0.02)
    w.add_argument("--quiet-seconds", type=int, default=30)
    w.add_argument("--quiet-max", type=int, default=900)
    w.add_argument("--require-quiet", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--definition", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--digest")
    r.add_argument("--translate", action="store_true")
    r.add_argument("--preamble")
    r.add_argument("--path", choices=("windows", "run"), default="windows")
    r.add_argument("--dt", type=float)
    g = r.add_mutually_exclusive_group()
    g.add_argument("--steps", type=int)
    g.add_argument("--end", type=float)
    r.add_argument("--observe-every", type=int)
    r.add_argument("--x2", choices=("on", "off", "as-is"), default="as-is")
    r.add_argument("--cap", type=float, default=0.002)
    r.add_argument("--row-checks", choices=("device", "host"), default="device")
    r.add_argument("--window-steps", type=int, default=256)
    r.add_argument("--save-rows", action="store_true")
    r.add_argument("--check")
    r.add_argument("--label", default="")
    c = sub.add_parser("compare")
    c.add_argument("--figure", required=True)
    c.add_argument("--twin")
    c.add_argument("--prefix", action="store_true")
    c.add_argument("--twin-rows")
    c.add_argument("--out", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--figures", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--markdown")
    t = sub.add_parser("selftest")
    t.add_argument("--scratch", help="a folder for the invented figures (default: the system's)")
    a = p.parse_args(argv)
    if a.command == "wrap":
        if not cmd:
            p.error("wrap needs a command after --")
        return cmd_wrap(a, cmd)
    if a.command == "run":
        sys.path.insert(0, str(ROOT))
        return cmd_run(a)
    if a.command == "compare":
        return cmd_compare(a)
    if a.command == "selftest":
        return cmd_selftest(a)
    return cmd_summary(a)


if __name__ == "__main__":
    sys.exit(main())
