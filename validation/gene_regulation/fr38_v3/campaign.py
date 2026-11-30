"""FR-38 v3's engine runs and tables: one run per process into its record, and the table its
registration's TABLE.md fixes, built from the records alone.

**A run** (`run`): the run's definition (worlds.definition) through the plain path,
`cells.execution.runner.run`, the path CRITERIA.md §3.7's admission reads, in stages that name a
refusal's kind (world_readouts.refusal_kind): `definition` (parse and bind), `admission`
(runner.timeline: the trace budget and the step checks) and `run`. Its record holds the run's
identity, the inputs file's path and sha256, the definition as parsed (`definition`), the outputs'
times and every series of world_readouts.readouts, the engine's checks at the end, X2's
declaration, the replacement events, the restart's checkpoint, a patch plant's patch, the refusal,
the source, the BLAS threads, the peak memory (the process's ru_maxrss and the scope's
memory.peak) and the wall times. A plant's patch (fr38_v3/plants/) is applied in the run's own
process before the run.

**The restart** (`A restart` and `Pa5`): part 1 runs the world to the checkpoint's time and writes
its final checkpoint through snapshot files (cells.records.io.write_snapshot, X2's run-level
record with it on an honest run); part 2, in a second process, loads them
(cells.records.io.load_snapshot) and runs the whole world from that checkpoint.

**A refused run** keeps no row: the plain path raises before it returns any (an engine stop
validates the rollout whole), so the entry's `t` is [] and its `series` {}, and `checks` is null.
Its kind follows reading 7, by stage and exception (refusal_kind; the README's table):
- the engine refusing the declaration before any row (a `ConfigError` at parse and bind, at the
  runner's timeline, or inside `runner.run`) is `definition`, in reading 4's forms;
- the driver or runner failing before any row without the engine refusing the declaration (the
  admission against the family's cap, part 2's checkpoint load, memory, a crash, the exporter) is
  `harness`, with the parsed forms, a part 2's declared `restart` block among them;
- `domain` and `check` are run-time kinds, with the failing row's time read from the stop's
  message (its accepted step, or the failing interval's end). `time_s` is null at every other
  kind, since a failed run writes no row.

An unregistered (run, key) is refused at launch, naming it, and writes nothing. Each run folder
also holds `run_manifest.json`, outside the table: the process's CPU affinity and its JAX
compilation-cache state.

**The table** (`table`): per family `table_<F>.json` and `SHA256SUMS`, by TABLE.md §1 to §5, from
the records alone: each entry's keys, the series the records hold, the echo of the definition in
the inputs file's vocabulary (echo; TABLE.md §3.1), the events, and the record's path and sha256.
The exporter writes nothing formed across runs, rungs or a host form.

Run: PYTHONPATH=src:. JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m
validation.gene_regulation.fr38_v3.campaign run --inputs FILE --run NAME --key KEY --out DIR
[--retry]; ... table --inputs FILE --records DIR --out DIR [--retry].
"""

import argparse
import hashlib
import json
import os
import platform
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np

from validation.gene_regulation import world_readouts as readout
from validation.gene_regulation.fr38_v3 import worlds

RECORD = "cells.fr38_v3.engine_run@1"
MANIFEST = "cells.fr38_v3.run_manifest@1"
TABLE = "cells.fr38_v3.engine_table@1"
UNITS = {"amount": "fmol", "energy": "pJ", "time": "s", "volume": "pL"}
PARTS = ("part 1", "part 2")
THROUGH = (
    "cells.records.io.write_snapshot at part 1's end; cells.records.io.load_snapshot in a "
    "second process for part 2"
)
INTERVAL = re.compile(r"on \[([-+0-9.eE]+), ([-+0-9.eE]+)\]")


def slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")


def record_dir(out, name, key):
    return Path(out) / slug(name) / slug(key)


# ------------------------------------------------------------------ the echo (TABLE.md §3.1)


def _value(x):
    return {"value": float(x)}


def echo(spec):
    """The run's world read back from the definition the engine parsed, in the inputs file's
    vocabulary, with exactly TABLE.md §3.1's echoed keys and `grid.step_s`."""
    from cells.definitions import pump_composite_spec as cs

    d = cs.to_dict(spec)
    m, e, x = d["model"], d["experiment"], d["execution"]
    ops = {o["law"]: o for o in m["operators"]}
    poly = ops[worlds.POLY]
    rate = {c["route_id"]: c["schedule"][0]["value"] for c in e.get("polymerisation_controls", [])}
    times = e["observation_times"]
    out = dict(
        grid=dict(
            horizon_s=float(e["end_time"]),
            output_every_s=float(times[1] - times[0]),
            step_s=float(x["dt"]),
        )
    )
    out["places"] = {
        c["id"]: dict(kind="cell", volume_pL=float(c["volume_pL"])) for c in m["cells"]
    }
    out["places"] |= {
        o["id"]: dict(
            kind="held bath" if o["reservoir"] else "finite node", volume_pL=float(o["volume_pL"])
        )
        for o in m["extracellular"]
    }
    patches = {}
    for mb in m["membranes"]:
        values = set(mb["permeability_m_per_s"].values())
        if len(values) != 1:
            raise ValueError(f"patch {mb['id']}: permeabilities {sorted(values)} have no one value")
        patches[mb["id"]] = dict(
            inside=mb["inside"],
            outside=mb["outside"],
            area_m2=float(mb["area_m2"]),
            permeability=float(values.pop()),
        )
    out["patches"] = patches
    weights = {}
    for moiety in m.get("moieties", []):
        for row, w in moiety["weights"].items():
            weights.setdefault(row, {})[moiety["id"]] = int(w)
    species = {}
    for s in m["species"]:
        entry = dict(valence=int(s["valence"]))
        if "standard_mu_RT" in s:
            entry["standard_mu_RT"] = float(s["standard_mu_RT"])
        if s["id"] in weights:
            entry["moieties"] = weights[s["id"]]
        species[s["id"]] = entry
    out["species"] = species
    out["starts"] = {
        p["id"]: {row: {"fmol": float(v)} for row, v in p["initial_amount_fmol"].items()}
        for p in (*m["cells"], *m["extracellular"])
    }
    events = sorted(e.get("replacement_events", []), key=lambda ev: ev["time"])
    rep = ops.get(worlds.REPLACEMENT)
    templates = {}
    if rep is not None:
        rates = {t["template_id"]: t["rates"] for t in poly.get("templates", [])}
        for t in rep["templates"]:
            slot = next(ev["slot"] for ev in events if ev["template"] == t["id"])
            templates[t["id"]] = dict(
                slot=slot,
                starts_fmol={row: {"fmol": float(v)} for row, v in t["amounts_fmol"].items()},
                rates={r: _value(v) for r, v in rates.get(t["id"], {}).items()},
            )
    out["templates"] = templates
    out["pools"] = {
        p["id"]: dict(cell=p["cell"], machines_copies=_integer(p["machines"], p["id"]))
        for p in poly["pools"]
    }
    pool_cell = {p["id"]: p["cell"] for p in poly["pools"]}
    chains = {}
    for c in poly["chains"]:
        r = c["release"]
        (fate,) = r["fates"]
        chains[c["id"]] = dict(
            cell=pool_cell[c["pool"]],
            draws={k: int(v) for k, v in c["draws"].items()},
            id=c["id"],
            k_I_per_mM_s=float(rate[c["id"]]),
            pool=c["pool"],
            product=c["product"],
            release=dict(
                durable_fraction=float(r["durable_fraction"]),
                dwell_s=float(r["dwell_s"]),
                fates=dict(durable=fate["durable"], short_lived=fate["short_lived"]),
                id=r["id"],
                initial_copies=_integer(r["initial_copies"][0], r["id"]),
                label_at=(r.get("label") or {}).get("at"),
                machine=r["machine"],
            ),
            releases={k: int(v) for k, v in c["releases"].items()},
            residues=int(c["residues"]),
            saturation_mM={k: float(v) for k, v in c["saturation_mM"].items()},
            speed_nt_per_s=float(c["speed_per_s"]),
            stages=int(c["stages"]),
            template_copies=int(c["template"]["copies"]),
        )
    out["chains"] = chains
    out["degradations"] = {
        d_["id"]: dict(
            row=d_["polymer"],
            place=d_["cell"],
            monomer=_one(d_["monomers"]),
            k_per_s=_value(rate[d_["id"]]),
        )
        for d_ in poly["degradations"]
    }
    out["outside_degradations"] = {
        d_["id"]: dict(
            row=d_["polymer"],
            node=d_["node"],
            monomer=_one(d_["monomers"]),
            k_per_s=_value(rate[d_["id"]]),
        )
        for d_ in poly.get("outside_degradations", [])
    }
    membranes = {mb["id"]: mb for mb in m["membranes"]}
    exports = {}
    for x_ in poly.get("exports", []):
        mb = membranes[x_["patch"]]
        chain = [
            c["id"]
            for c in poly["chains"]
            if pool_cell[c["pool"]] == mb["inside"] and c["product"] == x_["row"]
        ]
        if len(chain) != 1:
            raise ValueError(
                f"export {x_['id']}: chains {chain} in {mb['inside']} make {x_['row']}, not one"
            )
        exports[x_["id"]] = dict(
            row=x_["row"],
            chain=chain[0],
            cell=mb["inside"],
            patch=x_["patch"],
            node=mb["outside"],
            coupling={k: int(v) for k, v in x_["coupling"].items()},
            saturation_mM={k: float(v) for k, v in x_["saturation_mM"].items()},
            k_E_per_s=_value(rate[x_["id"]]),
        )
    out["exports"] = exports
    generation = {}
    replacements = []
    for ev in events:
        generation[ev["slot"]] = generation.get(ev["slot"], 0) + 1
        replacements.append(
            dict(
                time_s=float(ev["time"]),
                slot=ev["slot"],
                template=ev["template"],
                generation=generation[ev["slot"]],
            )
        )
    out["replacements"] = replacements
    owner = ops.get(worlds.LABELS)
    if owner is None:
        out["labels"] = None
    else:
        entries = owner["species"]
        first = entries[0]
        shares = {tuple(sorted(i["shares"].items())) for s in entries for i in s["initial"]}
        if len(shares) != 1:
            raise ValueError("the label owner's initial shares differ between places or rows")
        arrivals = e.get("label_arrivals", [])
        in_force = {a["schedule"][0]["label"] for a in arrivals if "source" not in a}
        if len(in_force) != 1:
            raise ValueError(f"the rows' labels in force {sorted(in_force)} are not one")
        labels = dict(
            rows=[s["id"] for s in entries],
            declared=list(first["labels"]),
            in_force=in_force.pop(),
            initial=dict(shares.pop()),
            producers={p["source"]: [w["label"] for w in p["windows"]] for p in first["producers"]},
        )
        schedules = {
            a["source"]: [dict(label=s["label"], time=float(s["time"])) for s in a["schedule"]]
            for a in arrivals
            if "source" in a
        }
        if schedules:
            labels["schedules"] = schedules
        out["labels"] = labels
        windows = {}
        for p in first["producers"]:
            for w in p["windows"]:
                windows[w["label"]] = dict(from_s=float(w["from"]), to_s=float(w["to"]))
        out["windows"] = windows
    return out


def _integer(x, what):
    if float(x) != int(x):
        raise ValueError(f"{what}: {x!r} is not a whole number of copies")
    return int(x)


def _one(monomers):
    (row,) = monomers
    return row


def role_echo(inputs, name, step, part=None):
    """The role's echo of the inputs file's family block (TABLE.md §3.1's role table)."""
    run = worlds.run_of(inputs, name)
    b = inputs["families"][run["family"]]
    base = worlds.run_of(inputs, worlds.honest_base(inputs, name))
    out = dict(
        grid=dict(
            horizon_s=float(
                b["restart"]["checkpoint_s"] if part == "part 1" else b["grid"]["horizon_s"]
            ),
            output_every_s=float(b["grid"]["output_every_s"]),
            step_s=float(step),
        )
    )
    out["places"] = b["places"]
    out["patches"] = b["patches"]
    out["species"] = {
        k: {f: v[f] for f in ("valence", "standard_mu_RT", "moieties") if f in v}
        for k, v in b["species"].items()
    }
    out["starts"] = {
        p: {row: {"fmol": v["fmol"]} for row, v in rows.items()} for p, rows in b["starts"].items()
    }
    out["templates"] = {
        t: dict(
            slot=v["slot"],
            starts_fmol={row: {"fmol": s["fmol"]} for row, s in v["starts_fmol"].items()},
            rates={r: {"value": s["value"]} for r, s in v["rates"].items()},
        )
        for t, v in b["templates"].items()
    }
    out["pools"] = b["pools"]
    out["chains"] = b["chains"]
    degs = dict(b["degradations"])
    if base["name"] == "D rate0":
        degs |= b["zero_rate_route"]
    change = run["change"] if run["plant_kind"] == "world data" else None
    if change:
        for path, value in change.items():
            if path.startswith("zero_rate_route."):
                _, route, key = path.split(".")
                degs[route] = dict(degs[route], **{key: value})
    out["degradations"] = {
        k: dict(
            row=v["row"],
            place=v["place"],
            monomer=v["monomer"],
            k_per_s={"value": v["k_per_s"]["value"]},
        )
        for k, v in degs.items()
    }
    out["outside_degradations"] = {
        k: dict(
            row=v["row"],
            node=v["node"],
            monomer=v["monomer"],
            k_per_s={"value": v["k_per_s"]["value"]},
        )
        for k, v in b["outside_degradations"].items()
    }
    out["exports"] = {
        k: {
            f: (dict(value=v[f]["value"]) if f == "k_E_per_s" else v[f])
            for f in (
                "row",
                "chain",
                "cell",
                "patch",
                "node",
                "coupling",
                "saturation_mM",
                "k_E_per_s",
            )
        }
        for k, v in b["exports"].items()
    }
    out["replacements"] = b["replacements"]
    if run["labelled"]:
        lab = b["labels"]
        labels = {f: lab[f] for f in ("rows", "declared", "in_force", "initial", "producers")}
        if change and "producers" in change:
            labels["declared"], labels["producers"] = (
                list(change["declared"]),
                dict(change["producers"]),
            )
            labels["schedules"] = {change["source_entry"]["source"]: change["schedule"]}
        out["labels"] = labels
        out["windows"] = b["windows"]
    else:
        out["labels"] = None
    return out


def compare_echo(found, expected, path="inputs"):
    """C0's rule (CRITERIA.md §3.0): the faults, [] where none. Reals to 10⁻¹² relative, a declared
    zero exactly; integers, strings and booleans exactly; every key and length."""
    faults = []
    if isinstance(expected, dict):
        if not isinstance(found, dict):
            return [f"{path}: {type(found).__name__}, not an object"]
        if set(found) != set(expected):
            return [f"{path}: keys {sorted(set(found) ^ set(expected))} differ"]
        for k in expected:
            faults += compare_echo(found[k], expected[k], f"{path}.{k}")
        return faults
    if isinstance(expected, list):
        if not isinstance(found, list) or len(found) != len(expected):
            return [f"{path}: a list of {len(expected)} expected"]
        for i, (a, b) in enumerate(zip(found, expected, strict=True)):
            faults += compare_echo(a, b, f"{path}[{i}]")
        return faults
    if isinstance(expected, bool) or isinstance(expected, str) or expected is None:
        return (
            []
            if found == expected and type(found) is type(expected)
            else [f"{path}: {found!r} != {expected!r}"]
        )
    if isinstance(expected, int):
        return (
            []
            if type(found) is int and found == expected
            else [f"{path}: {found!r} != {expected!r} (an integer)"]
        )
    if not isinstance(found, (int, float)) or isinstance(found, bool):
        return [f"{path}: {found!r} is not a number"]
    if expected == 0.0:
        return [] if found == 0.0 else [f"{path}: {found!r} is not the declared zero"]
    if abs(found - expected) > 1e-12 * max(abs(found), abs(expected)):
        return [f"{path}: {found!r} departs from {expected!r} beyond 1e-12"]
    return []


def events_of(spec):
    """The definition's replacement events (TABLE.md §3: `events`), in time order."""
    from cells.definitions import pump_composite_spec as cs

    events = sorted(
        cs.to_dict(spec)["experiment"].get("replacement_events", []), key=lambda ev: ev["time"]
    )
    out, generation = [], {}
    for ev in events:
        generation[ev["slot"]] = generation.get(ev["slot"], 0) + 1
        out.append(
            dict(
                kind="replacement",
                time_s=float(ev["time"]),
                slot=ev["slot"],
                template=ev["template"],
                generation=generation[ev["slot"]],
            )
        )
    return out


# ------------------------------------------------------------------ one run


def source():
    """TABLE.md §3's `source`: the revision and snapshot (engine_run.provenance), the versions, the
    BLAS threads and the machine's architecture."""
    import jax
    import scipy

    from validation.gene_regulation import engine_run

    found, diff = (
        engine_run.provenance(out=None)
        if (engine_run.ROOT / "SNAPSHOT.json").exists()
        else _checkout()
    )
    patch = found.get("snapshot_patch_sha256") or hashlib.sha256((diff or "").encode()).hexdigest()
    return dict(
        engine_revision=found["engine_revision"],
        checkout_dirty=bool(found["checkout_dirty"]),
        snapshot=found.get("snapshot") or "",
        snapshot_patch_sha256=patch,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        jax=jax.__version__,
        blas_threads=_blas_threads(),
        machine=platform.machine(),
    )


def _checkout():
    from validation.gene_regulation import engine_run

    revision = engine_run.git("rev-parse", "HEAD").strip()
    status = engine_run.git("status", "--porcelain", "--", "src", "validation", "tests").strip()
    diff = engine_run.git("diff", "--binary", "HEAD", "--", "src", "validation", "tests")
    return dict(engine_revision=revision, checkout_dirty=bool(status)), diff


def _blas_threads():
    """The loaded BLAS libraries' thread count, as the engine reads it back (blas_threads, D190)."""
    from cells.execution import blas_threads

    counts = {int(lib["num_threads"]) for lib in blas_threads.libraries()}
    if len(counts) != 1:
        raise RuntimeError(f"the BLAS libraries run at {sorted(counts)} threads, not one count")
    return counts.pop()


def memory_peak():
    """(the process's peak resident bytes, its scope's memory.peak in bytes or None)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    peak = None
    try:
        line = Path("/proc/self/cgroup").read_text().strip().splitlines()[-1]
        group = line.split(":", 2)[2]
        peak = int(Path(f"/sys/fs/cgroup{group}/memory.peak").read_text())
    except (OSError, ValueError, IndexError):
        peak = None
    return rss, peak


def checks(spec, result):
    """The engine's own checks at the end (TABLE.md §3: recorded, read by E1 and E2): X2's
    run-level record, and each own-ledger operator's ledgers at the final state."""
    from cells.registry.models import get_model

    model = get_model(spec.model)
    _, p = model.initial_values(spec)
    state = result.final.state
    rec = result.final.energy_check
    x2 = None
    if rec is not None:
        x2 = {
            k: _leaf(getattr(rec, k))
            for k in (
                "residual",
                "sum_a",
                "sum_abs_a",
                "sum_held_d",
                "counted_q",
                "held_out_of_band",
                "max_ratio",
                "max_integration_error",
                "max_held_ratio",
                "last_integration_error",
            )
        }
    own = {
        op.LAW_ID: {k: _leaf(v) for k, v in op.own_ledgers(state, p, xp=np).items()}
        for op in model.own_ledger_operators
    }
    return dict(energy_check=x2, own_ledgers=own)


def _leaf(v):
    a = np.asarray(v)
    if a.ndim == 0:
        return a.item() if a.dtype.kind in "biu" else float(a)
    return [_leaf(x) for x in a]


def energy_declaration(spec):
    """TABLE.md §3's `energy_check`, from the whole definition (`spec.to_dict()`): the composite's
    own serializer (pump_composite_spec.to_dict) leaves the opt-in execution blocks out."""
    x = spec.to_dict()["execution"].get("energy_check")
    if x is None:
        return None
    other = {k: v for k, v in x.items() if k not in ("check", "integration_error_cap")}
    return dict(id=x["check"], cap=float(x["integration_error_cap"]), other=other)


def failed_time(error, times):
    """The failing row's time from a stop's message (module docstring), or None."""
    step = readout.failed_step(error)
    if step is not None and 0 <= step < len(times):
        return float(times[step])
    found = INTERVAL.search(str(error))
    return None if found is None else float(found.group(2))


class DriverRefusal(Exception):
    """The driver's own refusal before any row (reading 7, item 2: kind `harness`)."""


def admit(spec):
    """The driver's admission against its family's cap (reading 7, item 2): the engine's own
    whole-grid estimate, resources.trace_bytes + energy_check.trace_bytes as runner._trace_budget
    forms it, against max_trace_bytes. Returns the estimate; above the cap, a DriverRefusal."""
    from cells.execution import energy_check as energy
    from cells.execution.grid import EventGrid
    from cells.execution.resources import trace_bytes

    steps = len(EventGrid(spec)) - 1
    estimate = int(trace_bytes(spec, steps) + energy.trace_bytes(spec, steps))
    if estimate > spec.execution.max_trace_bytes:
        raise DriverRefusal(
            f"the admission estimate, {estimate} bytes over {steps} steps, exceeds the family's "
            f"cap, max_trace_bytes {spec.execution.max_trace_bytes}"
        )
    return estimate


def declared_restart(inputs, family, spec):
    """A part 2's `restart` block as its declaration states it (TABLE.md §3; reading 7, item 2, at
    a failed load): the registered checkpoint time (the family's `restart.checkpoint_s`), that
    time's step index on the parsed definition's own grid, and `through`. Nothing is read from
    a checkpoint."""
    from cells.execution.grid import EventGrid

    time_s = float(inputs["families"][family]["restart"]["checkpoint_s"])
    return dict(time_s=time_s, step_index=int(EventGrid(spec).exact_index(time_s)), through=THROUGH)


def refusal_kind(error, stage, model):
    """(kind, at_parse) of a refusal at `stage`, by reading 7 (the README's table); at_parse: the
    entry takes reading 4's forms."""
    from cells.definitions.specs import ConfigError
    from cells.execution.errors import NumericalError

    if stage in ("cap", "load", "export") or isinstance(error, DriverRefusal):
        return "harness", False  # The driver or runner failed, the declaration not refused.
    if isinstance(error, ConfigError) and stage in ("definition", "admission", "run"):
        return "definition", True  # The engine refused the declaration before any row.
    if isinstance(error, NumericalError) and stage == "run":
        return readout.refusal_kind(error, "run", model), False  # domain or check, at run time.
    return "harness", False  # Memory, a crash, anything else the engine did not raise.


def compilation_cache():
    """This process's JAX compilation-cache state: the environment's switches and JAX's settings."""
    import jax

    env = {
        k: os.environ.get(k) for k in ("JAX_ENABLE_COMPILATION_CACHE", "JAX_COMPILATION_CACHE_DIR")
    }
    settings = {}
    for name in ("jax_enable_compilation_cache", "jax_compilation_cache_dir"):
        value = getattr(jax.config, name, None)
        settings[name] = value if value is None or isinstance(value, (bool, str)) else str(value)
    return dict(environment=env, jax=settings)


def run(inputs_path, name, key, out, *, retry=False, part=None):
    """One run into its record (module docstring); returns the record's path. An unregistered
    (run, key) is refused at launch, naming it, and writes nothing."""
    started = time.perf_counter()
    inputs, path, sha = worlds.load(inputs_path)
    run_ = worlds.run_of(inputs, name)  # Refuses an unregistered run, by name.
    registered = worlds.keys(inputs, name, retry)
    if key not in registered:
        where = "the retry's" if retry else "the first rungs'"
        raise ValueError(
            f"({name!r}, {key!r}) is not registered: {where} keys of {name!r} are {registered}"
        )
    step = _step(inputs, run_, key, retry)
    part = key if key in PARTS else None
    folder = record_dir(out, name, key)
    folder.mkdir(parents=True, exist_ok=True)
    record = dict(
        kind=RECORD,
        run=name,
        family=run_["family"],
        role=run_["role"],
        key=key,
        retry=retry,
        step_s=step,
        inputs=str(path),
        inputs_sha256=sha,
        status="refused",
        refusal=None,
        t=[],
        series={},
        checks=None,
        events=[],
        definition=None,
        parsed=False,
        energy_check=None,
        restart=None,
        host_patch=None,
        steps=None,
        source=None,
    )
    stage, spec, model, grid, submitted = "definition", None, None, None, None
    try:
        record["source"] = source()
        from cells.definitions.specs import parse_spec
        from cells.execution import runner
        from cells.registry.models import get_model

        raw = worlds.definition(inputs, name, step, part)
        # As submitted, until the engine has parsed it (reading 4: a parse refusal keeps it).
        submitted = json.loads(json.dumps(raw, allow_nan=False))
        record["definition"] = submitted
        spec = parse_spec(raw)
        record.update(
            definition=_definition(spec),
            parsed=True,
            events=events_of(spec),
            energy_check=energy_declaration(spec),
        )
        if part == "part 2":  # Its parsed form carries the declared restart block (TABLE:59).
            record["restart"] = declared_restart(inputs, run_["family"], spec)
        model = get_model(spec.model)
        model.initial_values(spec)
        if run_["plant_kind"] == "in-process patch":  # After the parse, before the first compile.
            from validation.gene_regulation.fr38_v3 import plants

            record["host_patch"] = plants.apply(name, part, spec, run_["change"]["change"])
        stage = "cap"
        admit(spec)
        stage = "admission"
        grid = runner.timeline(spec, energy_check=True)
        checkpoint = None
        if part == "part 2":
            stage = "load"
            from cells.records.io import load_snapshot

            checkpoint = load_snapshot(record_dir(out, name, "part 1") / "checkpoint").checkpoint
            declared = record["restart"]
            found = (float(checkpoint.time), int(checkpoint.step_index))
            if found != (declared["time_s"], declared["step_index"]):
                raise DriverRefusal(
                    f"the checkpoint at {found[0]} s, step {found[1]}, is not the declared one at "
                    f"{declared['time_s']} s, step {declared['step_index']}"
                )
            runner.validate_checkpoint(
                spec, runner.with_energy_record(spec, checkpoint), grid, energy_check=True
            )
        stage = "run"
        result = runner.run(spec, checkpoint)
        stage = "export"
        if part == "part 1":
            from cells.records.io import write_snapshot

            write_snapshot(folder / "checkpoint", spec, result.final)
        loss = [
            *inputs["families"][run_["family"]]["degradations"],
            *inputs["families"][run_["family"]].get("zero_rate_route", {}),
            *inputs["families"][run_["family"]]["outside_degradations"],
        ]
        origin = readout.origin_row(spec) if part == "part 2" else None  # Its t = 0 row.
        series = readout.readouts(spec, result, loss_order=loss, origin=origin)
        t = [float(x) for x in np.asarray(result.observations.times)]
        for k, v in series.items():
            v = np.asarray(v, dtype=float)
            if v.shape != (len(t),) or not np.all(np.isfinite(v)):
                raise ValueError(f"series {k}: shape {v.shape} or a non-finite value")
        record.update(
            status="completed",
            t=t,
            series={k: [float(x) for x in np.asarray(v)] for k, v in series.items()},
            checks=checks(spec, result),
            steps=int(len(result.times) - 1),
            diagnostics={k: float(v) for k, v in result.diagnostics.items()},
            timings={k: float(v) for k, v in result.timings.items()},
        )
    except Exception as error:  # noqa: BLE001 - every failure is recorded with its kind
        kind, at_parse = refusal_kind(error, stage, model)
        if at_parse:  # Reading 4's forms: nothing parsed is read back.
            record.update(
                definition=submitted, parsed=False, events=[], energy_check=None, restart=None
            )
        times = [] if grid is None else list(np.asarray(grid))
        record["refusal"] = dict(
            kind=kind,
            message=f"{type(error).__name__}: {error}",
            stage=stage,
            # A failed run writes no row, so only a run-time kind has a row's time (readings 5, 7).
            time_s=failed_time(error, times) if kind in ("domain", "check") else None,
        )
        record["t"], record["series"], record["checks"] = [], {}, None
    rss, peak = memory_peak()
    record.update(
        peak_rss_bytes=rss, scope_memory_peak_bytes=peak, wall_s=time.perf_counter() - started
    )
    target = folder / "record.json"
    target.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    manifest = dict(  # The run folder's own manifest, outside the table (the review's item 3).
        kind=MANIFEST,
        record=target.name,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        compilation_cache=compilation_cache(),
    )
    (folder / "run_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return target


def _step(inputs, run_, key, retry):
    if key in PARTS:
        return 0.25 if retry else 0.5
    return float(key)


def _definition(spec):
    """The engine's declaration as run: the whole definition, `spec.to_dict()`, which
    cells.execution.runner.run itself re-parses (the opt-in `execution.energy_check` included)."""
    return spec.to_dict()


# ------------------------------------------------------------------ the table


def entry(record, record_path, inputs):
    """A run's entry (TABLE.md §3) from its record alone."""
    from cells.definitions.specs import parse_spec

    name, key = record["run"], record["key"]
    part = key if key in PARTS else None
    # Reading 4: an entry refused at parse holds its declaration as submitted, with nothing read
    # back from it (`inputs` and `execution` null). Records before reading 4 carry no `parsed`.
    parsed = record.get("parsed", record["definition"] is not None)
    inputs_echo = echo(parse_spec(record["definition"])) if parsed else None
    data = Path(record_path).read_bytes()
    return dict(
        status=record["status"],
        run=name,
        role=record["role"],
        step_s=float(record["step_s"]),
        steps=int(record["steps"])
        if record["steps"] is not None
        else _expected_steps(inputs, record, part),
        t=record["t"],
        series=record["series"],
        events=record["events"],
        inputs=inputs_echo,
        definition=record["definition"],
        execution=_execution(record["definition"]) if parsed else None,
        energy_check=record["energy_check"],
        checks=record["checks"],
        restart=record["restart"],
        host_patch=record["host_patch"],
        refusal=None
        if record["refusal"] is None
        else {k: record["refusal"][k] for k in ("kind", "message", "time_s")},
        source=record["source"],
        record=str(record_path),
        record_sha256=hashlib.sha256(data).hexdigest(),
    )


def _execution(definition):
    """Amendment 1, item 1: the definition's execution block without `dt` and `energy_check`;
    null where no definition was parsed."""
    if definition is None:
        return None
    return {k: v for k, v in definition["execution"].items() if k not in ("dt", "energy_check")}


def _expected_steps(inputs, record, part):
    b = inputs["families"][record["family"]]
    horizon = b["grid"]["horizon_s"]
    if part == "part 1":
        horizon = b["restart"]["checkpoint_s"]
    elif part == "part 2":
        horizon = horizon - b["restart"]["checkpoint_s"]
    return int(round(horizon / float(record["step_s"])))


def table(inputs_path, records, out, *, retry=False):
    """table_<F>.json and SHA256SUMS in OUT (TABLE.md §1, §2) from the records under RECORDS."""
    inputs, _, _ = worlds.load(inputs_path)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sums = []
    for family in inputs["families"]:
        runs, missing = {}, []
        for run_ in inputs["runs"]:
            if run_["family"] != family:
                continue
            for key in worlds.keys(inputs, run_["name"], retry):
                path = record_dir(records, run_["name"], key) / "record.json"
                if not path.exists():
                    missing.append([run_["name"], key])
                    continue
                runs.setdefault(run_["name"], {})[key] = entry(
                    json.loads(path.read_text()), path, inputs
                )
        doc = dict(kind=TABLE, family=family, runs=runs, missing=missing, units=UNITS)
        name = f"table_{family}.json"
        data = (json.dumps(doc, indent=1, allow_nan=False) + "\n").encode()
        (out / name).write_bytes(data)
        sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run")
    one.add_argument("--inputs", default=None)
    one.add_argument("--run", required=True)
    one.add_argument("--key", required=True)
    one.add_argument("--out", required=True)
    one.add_argument("--retry", action="store_true")
    tab = sub.add_parser("table")
    tab.add_argument("--inputs", default=None)
    tab.add_argument("--records", required=True)
    tab.add_argument("--out", required=True)
    tab.add_argument("--retry", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "run":
        print(run(args.inputs, args.run, args.key, args.out, retry=args.retry))
    else:
        print(table(args.inputs, args.records, args.out, retry=args.retry))
    return 0


if __name__ == "__main__":
    sys.exit(main())
