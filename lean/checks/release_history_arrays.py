"""Save FR-38 release-window and restart arrays from a frozen Cells checkout for crossrev."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np


def capture(snapshot, output):
    snapshot = snapshot.resolve()
    manifest = json.loads((snapshot / "SNAPSHOT.json").read_text())
    sys.path[:0] = [str(snapshot / "lean/checks"), str(snapshot / "src"), str(snapshot)]
    import arrival_windows
    import release_restart

    from cells.execution import runner, windows
    from validation.gene_regulation import engine_run

    for module in (arrival_windows, release_restart, runner, windows, engine_run):
        assert Path(module.__file__).resolve().is_relative_to(snapshot)
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    output.mkdir(parents=True, exist_ok=False)
    report = {"revision": manifest["git_revision"], "patch": manifest["patch_sha256"]}
    read = engine_run.readouts
    window_cases = iter(("plain", "reused", "separate"))

    def save_readouts(spec, states):
        times, columns, checks = read(spec, states)
        case = next(window_cases)
        np.savez(output / f"{case}_observations.npz", time=times, **columns)
        steps = sorted(states)
        fields = {
            name: np.stack([getattr(states[k], name) for k in steps])
            for name in states[steps[0]]._fields
        }
        np.savez(output / f"{case}_states.npz", step=steps, **fields)
        return times, columns, checks

    with patch.object(engine_run, "readouts", save_readouts):
        report["windows"] = arrival_windows.development_release()
    assert next(window_cases, None) is None

    def capture_restart(policy):
        segments = iter(("full", "resumed"))

        def save_run(*args, **kwargs):
            result = runner.run(*args, **kwargs)
            np.savez(
                output / f"{policy}_{next(segments)}.npz",
                time=result.times,
                **result.history._asdict(),
            )
            return result

        with patch.object(release_restart, "run", save_run):
            result = release_restart.restart_control(policy)
        assert next(segments, None) is None
        return result

    report["restart"] = {policy: capture_restart(policy) for policy in ("returned", "held")}
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path, help="new directory for the ten array archives")
    args = parser.parse_args()
    capture(args.snapshot, args.output)
