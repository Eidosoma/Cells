"""FR-38 v3's parse-only check of every run's definition, and the draft of the execution-keys note.

For every run of an inputs file and every key it is registered at, the retry's included, and with
no step taken (CRITERIA.md §9's first-run rule: a parse of a registered declaration is not a run):
- the definition (worlds.definition) parses, binds and passes the plain path's admission
  (cells.execution.runner.timeline: the whole-grid trace budget and every step check, X2's among
  them);
- its echo (campaign.echo) equals its role's echo of the file (campaign.role_echo) under C0's rule;
- its working size W (the model's working_size) and its admission estimate at that step,
  resources.trace_bytes + energy_check.trace_bytes over the whole grid from t = 0 (R06), formed
  before the admission, so that an estimate above its cap is recorded by its size.

Per family:
- its execution block, the same at every run and key but `dt` and `energy_check` (amendment 1,
  item 1);
- its W: the largest over its runs, the labelled honest run's;
- its largest estimate over every run and key, the retry's included. Its one `max_trace_bytes`
  must cover every estimate: an estimate above the cap fails the check, and is reported for a
  new dated EXECUTION-KEYS note, since a cap is never raised in code. Whether the cap equals the
  largest estimate to the byte, as it does at its filing, is reported beside it;
- its one `max_steps` (worlds.MAX_STEPS, fixed for every inputs file): it must cover this file's
  retry, and on the registered file it is that horizon's ceil(horizon / 0.25 s) + 8;
- its execution block and W against the latest filed `spec/EXECUTION-KEYS-<date>.json`.

The draft note (amendment 1, item 1: `cells.fr38_v3.execution_keys@1`) is written for the author
to file: `families` maps each family to `{"execution": its keys without dt and energy_check, "W"}`.

python -m validation.gene_regulation.fr38_v3.parse_check OUT_FOLDER [--inputs FILE]
"""

import argparse
import json
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from validation.gene_regulation.fr38_v3 import campaign, worlds

KIND = "cells.fr38_v3.execution_keys@1"


def check_one(inputs, name, key, retry):
    from cells.definitions.specs import parse_spec
    from cells.execution import energy_check as energy
    from cells.execution import runner
    from cells.execution.grid import EventGrid
    from cells.execution.resources import trace_bytes
    from cells.registry.models import get_model

    run = worlds.run_of(inputs, name)
    part = key if key in campaign.PARTS else None
    step = campaign._step(inputs, run, key, retry)
    row = dict(run=name, key=key, retry=retry, family=run["family"], step_s=step)
    try:
        spec = parse_spec(worlds.definition(inputs, name, step, part))
        model = get_model(spec.model)
        model.initial_values(spec)
        steps = len(EventGrid(spec)) - 1
        estimate = int(trace_bytes(spec, steps) + energy.trace_bytes(spec, steps))
        row.update(estimate_bytes=estimate, W=int(model.working_size(spec)), steps=steps)
        runner.timeline(spec, energy_check=True)
        execution = spec.to_dict()["execution"]  # The whole definition's, X2's block included.
        faults = campaign.compare_echo(
            campaign.echo(spec), campaign.role_echo(inputs, name, step, part)
        )
        row.update(
            ok=not faults,
            echo_faults=faults,
            execution={k: v for k, v in execution.items() if k not in ("dt", "energy_check")},
            energy_check=execution.get("energy_check"),
        )
    except Exception as error:  # noqa: BLE001 - recorded, and the check fails
        row.update(ok=False, error=f"{type(error).__name__}: {error}")
    return row


def check(inputs_path=None):
    inputs, path, sha = worlds.load(inputs_path)
    rows = [
        check_one(inputs, run["name"], key, retry)
        for retry in (False, True)
        for run in inputs["runs"]
        for key in worlds.keys(inputs, run["name"], retry)
    ]
    note, filed = latest_note()
    families = {}
    for family in inputs["families"]:
        mine = [r for r in rows if r["family"] == family and "estimate_bytes" in r]
        done = [r for r in mine if "execution" in r]
        blocks = {json.dumps(r["execution"], sort_keys=True) for r in done}
        cap = int(worlds.MAX_TRACE_BYTES[family])
        largest = max((r["estimate_bytes"] for r in mine), default=None)
        execution = done[0]["execution"] if done else None
        W = max((r["W"] for r in mine), default=None)
        on_file = (filed or {}).get("families", {}).get(family)
        needed = (
            int(math.ceil(inputs["families"][family]["grid"]["horizon_s"] / worlds.FINEST_STEP_S))
            + 8
        )
        families[family] = dict(
            execution_blocks=len(blocks),
            execution=execution,
            W=W,
            W_by_run={r["run"]: r["W"] for r in mine},
            max_estimate_at_0_25=max(
                (r["estimate_bytes"] for r in mine if r["step_s"] == 0.25), default=None
            ),
            largest_estimate=largest,
            cap=cap,
            cap_minus_largest_estimate=None if largest is None else cap - largest,
            cap_equals_largest_estimate=largest == cap,
            cap_covers_every_run=all(r["estimate_bytes"] <= cap for r in mine),
            max_steps=int(worlds.MAX_STEPS[family]),
            max_steps_covers_the_retry=worlds.MAX_STEPS[family] >= needed,
            max_steps_is_this_horizons=worlds.MAX_STEPS[family] == needed,
            filed_note=note,
            matches_filed_note=None
            if on_file is None
            else (on_file.get("execution") == execution and on_file.get("W") == W),
        )
    ok = all(r["ok"] for r in rows) and all(
        f["execution_blocks"] == 1 and f["cap_covers_every_run"] and f["max_steps_covers_the_retry"]
        for f in families.values()
    )
    return dict(inputs=str(path), inputs_sha256=sha, ok=ok, families=families, rows=rows)


def latest_note():
    """(name, content) of the latest dated EXECUTION-KEYS note in the tree's spec folder, or
    (None, None) where none is filed."""
    notes = sorted((worlds.INPUTS.parent).glob("EXECUTION-KEYS-*.json"))
    if not notes:
        return None, None
    return notes[-1].name, json.loads(notes[-1].read_text())


def draft(result):
    """The execution-keys note's draft (module docstring), from a passing check."""
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=worlds.ROOT, check=True
    ).stdout.strip()
    return dict(
        kind=KIND,
        date=datetime.now(UTC).date().isoformat(),
        filed_by="draft by FR-38 v3's builder, for the author to file",
        engine_revision=revision,
        inputs_sha256=result["inputs_sha256"],
        families={
            f: dict(execution=v["execution"], W=v["W"]) for f, v in result["families"].items()
        },
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("--inputs", default=None)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = check(args.inputs)
    (out / "parse_check.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "EXECUTION-KEYS-draft.json").write_text(json.dumps(draft(result), indent=1) + "\n")
    bad = [r for r in result["rows"] if not r["ok"]]
    print(
        json.dumps(
            dict(
                ok=result["ok"],
                rows=len(result["rows"]),
                failing=len(bad),
                families={
                    f: {
                        k: v[k]
                        for k in (
                            "execution_blocks",
                            "W",
                            "largest_estimate",
                            "cap",
                            "cap_equals_largest_estimate",
                            "cap_covers_every_run",
                            "matches_filed_note",
                            "max_steps_is_this_horizons",
                        )
                    }
                    for f, v in result["families"].items()
                },
                first_failures=bad[:3],
            ),
            default=str,
        )[:6000]
    )
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
