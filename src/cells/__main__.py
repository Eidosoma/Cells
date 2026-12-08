"""Command line: validate, run, resume, and explicitly branch a saved world."""

import argparse
import json
import sys
from pathlib import Path

from cells import __version__
from cells.definitions.specs import ConfigError, load_spec, read_json
from cells.ensemble.families import parked
from cells.execution.batch import branch_batch_checkpoints, load_batch, plan_batch, run_batch
from cells.execution.batch_windows import plan_batch_windows
from cells.execution.runner import NumericalError, branch_checkpoint, run, timeline
from cells.execution.windows import WindowPolicy, plan_windows
from cells.records.batch_io import load_batch_snapshot, write_batch_run
from cells.records.batch_window_io import write_windowed_batch
from cells.records.io import load_snapshot, write_run
from cells.records.window_io import write_windowed_run
from cells.registry.models import get_model


def _add_inputs(command):
    command.add_argument(
        "--inputs",
        type=Path,
        metavar="FILE.json",
        help="a JSON object that says what the definition was made from, recorded as "
        "provenance.inputs in the run's manifest",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cells", description=__doc__)
    parser.add_argument("--version", action="version", version=f"Cells {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("assembly", help="stochastic molecular assembly on CPU or GPU")
    commands.add_parser("assembly-pool", help="finite material and breakable assembly bonds")
    commands.add_parser("ensemble", help="balanced independent assembly worlds across GPUs")
    commands.add_parser(
        "stationary", help="opt-in stationary states, stability and continuation (read-only)"
    )
    commands.add_parser(
        "declarations", help="write the declarations manifest (cells.declarations@3)"
    )
    validate = commands.add_parser("validate", help="validate a definition and its resource bounds")
    validate.add_argument("config", type=Path)
    audit = commands.add_parser(
        "audit-thermodynamics",
        help="audit standard potentials, reference conditions, and thermodynamic loop closure",
    )
    audit.add_argument("config", type=Path)
    audit.add_argument(
        "--strict-sources",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="require source and reference-condition provenance on every declared standard_mu_RT "
        "(default: inherit from model thermodynamic_references, else false)",
    )
    audit.add_argument(
        "--temperature-tolerance-K",
        type=float,
        default=None,
        help="maximum unbridged |T_ref - model.temperature_K| in kelvin "
        "(default: inherit from model thermodynamic_references, else 1e-9)",
    )
    audit.add_argument(
        "--loop-tolerance-RT",
        type=float,
        default=None,
        help="explicit override for closed-loop residual tolerance in RT units "
        "(default: inherit from model thermodynamic_references, else rounding/law bands)",
    )
    fresh = commands.add_parser("run", help="run a fresh configured world")
    fresh.add_argument("config", type=Path)
    resume = commands.add_parser("resume", help="continue under a snapshot's unchanged definition")
    resume.add_argument("snapshot", type=Path)
    branch = commands.add_parser("branch", help="continue with explicitly changed future inputs")
    branch.add_argument("snapshot", type=Path)
    branch.add_argument("config", type=Path)
    for command in (fresh, resume, branch):
        command.add_argument(
            "--output", type=Path, required=True, help="new directory; never overwritten"
        )
        command.add_argument("--checkpoint-at", type=float, action="append", default=[])
        _add_inputs(command)
    batch = commands.add_parser("batch", help="validate/run/resume/branch independent worlds")
    batch_commands = batch.add_subparsers(dest="batch_command", required=True)
    for name in ("validate", "run", "resume", "branch"):
        command = batch_commands.add_parser(name)
        if name in ("resume", "branch"):
            command.add_argument("snapshot", type=Path)
        if name in ("validate", "run", "branch"):
            command.add_argument("config", type=Path)
        if name != "validate":
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--checkpoint-at", type=float, action="append", default=[])
            _add_inputs(command)
    batch_windowed = batch_commands.add_parser(
        "windowed", help="bounded rounds with independent clocks and complete cohort checkpoints"
    )
    cohort_commands = batch_windowed.add_subparsers(dest="cohort_command", required=True)
    for name in ("validate", "run", "resume", "branch"):
        command = cohort_commands.add_parser(name)
        if name in ("resume", "branch"):
            command.add_argument("snapshot", type=Path)
        if name in ("validate", "run", "branch"):
            command.add_argument("config", type=Path)
        command.add_argument("--window-steps", type=int, default=256)
        command.add_argument(
            "--recording", choices=("full", "observations", "checkpoints"), default="observations"
        )
        if name != "validate":
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--checkpoint-every-windows", type=int, default=0)
            _add_inputs(command)
    windowed = commands.add_parser("windowed", help="bounded single-world execution and recording")
    window_commands = windowed.add_subparsers(dest="window_command", required=True)
    for name in ("validate", "run", "resume", "branch"):
        command = window_commands.add_parser(name)
        if name in ("resume", "branch"):
            command.add_argument("snapshot", type=Path)
        if name in ("validate", "run", "branch"):
            command.add_argument("config", type=Path)
        command.add_argument("--window-steps", type=int, default=256)
        command.add_argument(
            "--recording", choices=("full", "observations", "checkpoints"), default="observations"
        )
        command.add_argument(
            "--row-checks",
            choices=("host", "device"),
            default="host",
            help="where every accepted row is checked (execution/row_checks.py; default host)",
        )
        if name != "validate":
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--checkpoint-at", type=float, action="append", default=[])
            _add_inputs(command)
    return parser


def _inputs(path, spec):
    """The --inputs object for a run's provenance, or None where no file is given: what the
    definition (a batch's, for a batch) was made from, recorded as it is. The run follows none of
    it. An object that lists the definitions it is about (`definitions_sha256`, their fingerprints)
    is refused beside any other."""
    if path is None:
        return None
    value = read_json(path)
    if not isinstance(value, dict):
        raise ConfigError(f"--inputs takes a JSON object: {path}")
    about = value.get("definitions_sha256", [spec.fingerprint])
    if not isinstance(about, list) or spec.fingerprint not in about:
        raise ConfigError(
            f"The inputs of {path} are another definition's: their definitions_sha256 do not list "
            f"this one's, {spec.fingerprint}"
        )
    return value


def _batch_main(args):
    if args.batch_command == "windowed":
        return _batch_window_main(args)
    if args.batch_command == "validate":
        plan = plan_batch(load_batch(args.config))
        return {
            "status": "valid",
            "worlds": len(plan.spec.worlds),
            "sha256": plan.spec.fingerprint,
            "estimated_working_bytes": plan.estimated_working_bytes,
            "padded_step_bound": plan.padded_step_bound,
        }
    if args.output.exists():
        raise ConfigError(f"Output already exists; choose a new directory: {args.output}")
    checkpoints = None
    provenance = {"operation": f"batch_{args.batch_command}"}
    if args.batch_command == "run":
        spec = load_batch(args.config)
    else:
        saved = load_batch_snapshot(args.snapshot)
        spec, checkpoints = saved.spec, saved.checkpoints
        provenance["parent_batch_snapshot_sha256"] = saved.fingerprint
        if args.batch_command == "branch":
            spec = load_batch(args.config)
            checkpoints = branch_batch_checkpoints(saved.spec, checkpoints, spec)
    provenance["inputs"] = _inputs(args.inputs, spec)
    result = run_batch(spec, checkpoints)
    return write_batch_run(
        args.output, result, checkpoint_times=tuple(args.checkpoint_at), provenance=provenance
    ) | {"output": str(args.output)}


def _batch_window_main(args):
    policy = WindowPolicy(args.window_steps, args.recording)
    if args.cohort_command == "validate":
        plan = plan_batch_windows(load_batch(args.config), policy)
        return {
            "status": "valid",
            "worlds": len(plan.spec.worlds),
            "sha256": plan.spec.fingerprint,
            "rounds": max(p.window_count for p in plan.worlds),
            "estimated_working_bytes": plan.estimated_working_bytes,
            "padded_step_bound": plan.padded_step_bound,
            "policy": policy.to_dict(),
        }
    if args.output.exists():
        raise ConfigError(f"Output already exists; choose a new directory: {args.output}")
    checkpoints = None
    provenance = {"operation": f"windowed_batch_{args.cohort_command}"}
    if args.cohort_command == "run":
        spec = load_batch(args.config)
    else:
        saved = load_batch_snapshot(args.snapshot)
        spec, checkpoints = saved.spec, saved.checkpoints
        provenance["parent_batch_snapshot_sha256"] = saved.fingerprint
        if args.cohort_command == "branch":
            spec = load_batch(args.config)
            checkpoints = branch_batch_checkpoints(saved.spec, checkpoints, spec)
    provenance["inputs"] = _inputs(args.inputs, spec)
    return write_windowed_batch(
        args.output,
        spec,
        policy,
        checkpoints,
        checkpoint_every_windows=args.checkpoint_every_windows,
        provenance=provenance,
    ) | {"output": str(args.output)}


def _fixed_step(spec):
    """spec, if its model runs on the fixed-step runner. A model that declares its own runner
    (RUNNER: the entry's dotted name) is refused, naming it, before any time grid is built."""
    runner = getattr(get_model(spec.model), "RUNNER", None)
    if runner is not None:
        raise ConfigError(
            f"{type(spec.model).__name__} runs on its own runner, {runner}; "
            "`cells validate` and `cells run` take fixed-step models only"
        )
    return spec


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args and parked(args[0]):
        print(f"cells: {parked(args[0])}", file=sys.stderr)
        return 2
    if args and args[0] == "stationary":
        from cells.analysis.cli import main as stationary_main

        return stationary_main(args[1:])
    if args and args[0] == "declarations":
        from cells.registry.declarations import main as declarations_main

        return declarations_main(args[1:])
    if args and args[0] == "assembly-pool":
        from cells.assembly_pool.cli import main as pool_main

        return pool_main(args[1:])
    if args and args[0] == "ensemble":
        from cells.ensemble.cli import main as ensemble_main

        return ensemble_main(args[1:])
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "assembly":
        from cells.assembly.cli import main as assembly_main

        return assembly_main(argv[1:])
    args = _parser().parse_args(argv)
    try:
        if args.command == "windowed":
            print(json.dumps(_window_main(args), indent=2))
            return 0
        if args.command == "batch":
            print(json.dumps(_batch_main(args), indent=2))
            return 0
        if args.command == "audit-thermodynamics":
            from cells.registry.thermodynamic_consistency import audit_spec

            spec = load_spec(args.config)
            report = audit_spec(
                spec,
                strict_sources=args.strict_sources,
                temperature_tolerance_K=args.temperature_tolerance_K,
                loop_tolerance_RT=args.loop_tolerance_RT,
            )
            print(json.dumps(report, indent=2))
            return 0 if report["ok"] else 2
        if args.command == "validate":
            spec = _fixed_step(load_spec(args.config))
            # The scalar runner's grid, which a step-doubled energy check (execution.energy_check,
            # FR-18's X2) runs on: a recorded exception, added by the @3 owner at the lead's word.
            grid = timeline(spec, energy_check=True)
            print(
                json.dumps({"status": "valid", "steps": len(grid) - 1, "sha256": spec.fingerprint})
            )
            return 0
        if args.output.exists():
            raise ConfigError(f"Output already exists; choose a new directory: {args.output}")
        checkpoint = None
        provenance = {"operation": args.command}
        if args.command == "run":
            spec = _fixed_step(load_spec(args.config))
        else:
            snapshot = load_snapshot(args.snapshot)
            checkpoint = snapshot.checkpoint
            spec = snapshot.spec
            provenance.update(
                {
                    "parent_snapshot_sha256": snapshot.fingerprint,
                    "parent_definition_sha256": snapshot.spec.fingerprint,
                    "branch_time": checkpoint.time,
                }
            )
            if args.command == "branch":
                spec = load_spec(args.config)
                checkpoint = branch_checkpoint(snapshot.spec, checkpoint, spec)
        provenance["inputs"] = _inputs(args.inputs, spec)
        result = run(spec, checkpoint)
        summary = write_run(
            args.output, result, checkpoint_times=tuple(args.checkpoint_at), provenance=provenance
        )
        print(json.dumps({**summary, "output": str(args.output)}, indent=2))
        return 0
    except (ConfigError, NumericalError, OSError) as exc:
        print(f"cells: {exc}", file=sys.stderr)
        return 2


def _window_main(args):
    policy = WindowPolicy(args.window_steps, args.recording, args.row_checks)
    if args.window_command == "validate":
        plan = plan_windows(load_spec(args.config), policy)
        return {
            "status": "valid",
            "sha256": plan.spec.fingerprint,
            "steps": len(plan.grid) - 1,
            "windows": plan.window_count,
            "estimated_working_bytes": plan.estimated_working_bytes,
            "max_observations_per_window": plan.max_observations,
            "policy": policy.to_dict(),
        }
    if args.output.exists():
        raise ConfigError(f"Output already exists; choose a new directory: {args.output}")
    checkpoint = None
    provenance = {"operation": f"windowed_{args.window_command}"}
    if args.window_command == "run":
        spec = load_spec(args.config)
    else:
        saved = load_snapshot(args.snapshot)
        spec, checkpoint = saved.spec, saved.checkpoint
        provenance.update(
            parent_snapshot_sha256=saved.fingerprint,
            parent_definition_sha256=spec.fingerprint,
            branch_time=checkpoint.time,
        )
        if args.window_command == "branch":
            spec = load_spec(args.config)
            checkpoint = branch_checkpoint(saved.spec, checkpoint, spec)
    provenance["inputs"] = _inputs(args.inputs, spec)
    return write_windowed_run(
        args.output,
        spec,
        policy,
        checkpoint,
        checkpoint_times=args.checkpoint_at,
        provenance=provenance,
    ) | {"output": str(args.output)}


if __name__ == "__main__":
    raise SystemExit(main())
