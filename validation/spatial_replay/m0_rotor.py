"""Milestone 0 of spatial replay v2: one free overdamped rotor, in two arms, run and recorded.

A development run (visualizer/docs/spatial_replay_v2/MILESTONE_0.md; FOR_THE_LEAD.md, question 4),
not judged and not rotary-load-v1: a world of its own, written here, that makes no claim. It runs
each arm through the engine's runner, saves it through ``write_run``, and records both arms as one
source package of the contract (``cells.records.spatial_replay``).

Engine models run (AGENTS.md): ``cells.model.resolved_pump_tissue@3`` with
``cells.kind.transporter@1``, its rotor axis (``cycle_rotor``) and the overdamped rotor of FR-61
and FR-62 (laws/mechanics/overdamped_rotor.py), solved by ARS(2,2,2). One cell, one outside node
and one membrane patch, all inert (one neutral species, no permeability, pump, channel, junction or
face), and on the patch one free rotor (``count`` 1, an outside agent, no turning population):
γ ω = τ_x and dθ/dt = ω. The agent's torque is 8 pN nm from 0 s, -8 from 2 s and 0 from 3 s,
and the run ends at 3.5 s, so the last change lies strictly inside it. The arms differ in the
drag alone: 0.25 and 0.5 pN nm s/rad, so the speed is 32 and 16 rad/s and then halves again.
The step is 1/64 s, and every change of the torque is a step boundary.

What the driver does beside the run, and the recorder does not:
- **The speed at every step.** A rotor's speed is a readout, saved only at
  ``experiment.observation_times``. Every accepted time is listed there, taken from the engine's
  own grid (``runner.timeline``), never as k times the step, and the grid is computed again with
  them listed: a run whose grid moves, whose accepted times are not that grid, or whose
  observation times are not its accepted times, is refused.
- **The schedule.** The torque and its changes are read from the definition the run used
  (``experiment.rotor_controls``), since a run saves no control. Each change is matched to the
  run's own accepted time, the same float64 number, which is then the event's time, the cut of
  the mechanics stream and the control stream's sample (A4).
- **The rows at a change.** The run saves one row at a change of the torque, holding the speed of
  the step that starts there (FOR_THE_LEAD.md, Open 6). The speed is a held track recorded
  ``after``: the earlier segment's last row is masked and never filled in. The angle and the two
  totals do not jump and hold the saved value in both rows.
- **The picture.** The model has no geometry and fixes no axis in space: the mount frame, its axis
  and the shapes are illustrative, and the package says that the direction drawn is a convention
  of the picture (SPECIFICATION.md, section 7.4).
- **What the arms are.** The package declares each run's parameters (the drag, the step and the
  end; the torque's schedule is its track and its events) and states its two arms as a sweep over
  the drag, the one parameter they differ in (``comparison``): neither arm is called a control.

Layout under OUT: ``engine/<arm>/``, ``write_run``'s folder for each arm; ``package/``, the source
package. A run from a checkout says in words that it used no frozen snapshot; the real run of
Milestone 0 is made from a frozen snapshot of landed code.

Usage: PYTHONPATH=src python -m validation.spatial_replay.m0_rotor OUT [--no-jit] [--created-utc T]
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from cells.definitions.specs import parse_spec
from cells.execution import runner
from cells.kinds import transporter
from cells.records import io
from cells.records import spatial_replay as rec

MODEL = "cells.model.resolved_pump_tissue@3"
KIND = transporter.KIND_ID
SOLVER = "cells.solver.imex_ars222_face_electromigration@1"
FIELD_SOLVER = "cells.solver.capacitive_reduction_gauged_damped_newton@2"
CLOSURE = "cells.field_closure.resolved_capacitor_components_current_continuity@1"
ROUTE_LAW = "cells.route.constant_field@1"
ROTOR, AGENT, PATCH, CELL, OUTSIDE, SPECIES = "rotor", "agent", "patch", "cell", "outside", "inert"

STEP_S = 1.0 / 64.0
END_S = 3.5
TORQUE_PN_NM = ((0.0, 8.0), (2.0, -8.0), (3.0, 0.0))  # (from time, torque): right-continuous
ARMS = (("drag-1x", 0.25), ("drag-2x", 0.5))  # (run id, drag in pN nm s/rad)
STATUS = "Development run of spatial replay v2, Milestone 0: for development only, not judged"
LICENCE = "MIT"  # The repository's own.
VISIBILITY = "public"  # The repository's own world, said: the recorder has no default for it.

ILLUSTRATIVE = {
    "kind": "illustrative",
    "says": (
        "Drawn for the picture. The model turns the rotor in one dimension and has no geometry: "
        "no place, axis or size in space is a state of it, and the direction drawn is a "
        "convention of the picture."
    ),
}
SIMULATED = {
    "kind": "simulated",
    "provider_ref": MODEL,
    "says": "Saved by the engine at every accepted step.",
}
PRESCRIBED = {
    "kind": "prescribed",
    "provider_ref": "experiment.rotor_controls",
    "says": "The experiment's schedule of the outside agent's torque, as the run applied it.",
}
IDENTITY = {"position": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}


class WorldRefused(ValueError):
    """A run of this world that the driver does not record."""


# ------------------------------------------------------------------ the world


def definition(drag, *, jit, observation_times=(0.0,)):
    """The engine's definition of one arm (the module docstring)."""

    def node(name, outside):
        node = dict(
            id=name,
            volume_pL=1.0,
            initial_amount_fmol={SPECIES: 1.0},
            fixed_charge_equivalent_fmol=0.0,
            initial_charge_C=0.0,
        )
        return node | (dict(reservoir=True, boundary_potential_V=0.0) if outside else {})

    patch = dict(
        id=PATCH,
        inside=CELL,
        outside=OUTSIDE,
        area_m2=1e-10,
        capacitance_F=1e-12,
        permeability_m_per_s={SPECIES: 0.0},
        law=ROUTE_LAW,
        pump=None,
        calcium_pump=None,
    )
    rotor = dict(
        id=ROTOR,
        host=PATCH,
        count=1,
        drag=dict(value=drag, per="rad_per_s"),
        external_source=AGENT,
    )
    model = dict(
        id=MODEL,
        temperature_K=298.15,
        species=[dict(id=SPECIES, valence=0)],
        cells=[node(CELL, False)],
        extracellular=[node(OUTSIDE, True)],
        membranes=[patch],
        junctions=[],
        faces=[],
        closure=dict(law=CLOSURE, gauge_reference=None),
        channels=[],
        transporters={"populations": [], "rotors": [rotor]},
    )
    torque = [{"time": t, "torque_pN_nm": value} for t, value in TORQUE_PN_NM]
    experiment = dict(
        end_time=END_S,
        observation_times=[float(t) for t in observation_times],
        membrane_controls=[dict(membrane_id=PATCH, schedule=[dict(time=0.0, availability=1.0)])],
        junction_controls=[],
        pump_controls=[],
        calcium_pump_controls=[],
        channel_controls=[],
        rotor_controls=[{"rotor_id": ROTOR, "torque": torque}],
    )
    execution = dict(
        dt=STEP_S,
        capacity=1,
        extracellular_capacity=1,
        membrane_capacity=1,
        edge_capacity=0,
        face_capacity=1,
        channel_capacity=0,
        backend="cpu",
        jit=jit,
        precision="float64",
        solver=SOLVER,
        field_solver=FIELD_SOLVER,
        max_steps=round(END_S / STEP_S) + 8,
        max_trace_bytes=2**31,
        material_balance_atol_fmol={SPECIES: 1e-11},
    )
    return dict(schema_version=1, model=model, experiment=experiment, execution=execution)


def observed_spec(drag, *, jit):
    """The arm's parsed definition with every accepted time listed as an observation time, and its
    grid: the engine's own, computed before and after listing them, which must be the same."""
    grid = runner.timeline(parse_spec(definition(drag, jit=jit)))
    spec = parse_spec(definition(drag, jit=jit, observation_times=grid.tolist()))
    again = runner.timeline(spec)
    if again.dtype != np.float64 or again.tobytes() != grid.tobytes():
        raise WorldRefused("listing the accepted times as observation times moved the grid")
    return spec, grid


def run_arm(drag, *, jit):
    """One arm, run: (its result, the grid it was to run on). Refused where its accepted times
    are not that grid or its observation times not its accepted times, bit for bit."""
    spec, grid = observed_spec(drag, jit=jit)
    result = runner.run(spec)
    times = np.asarray(result.times)
    if times.dtype != np.float64 or times.tobytes() != grid.tobytes():
        raise WorldRefused("the run's accepted times are not the grid it was given")
    if np.asarray(result.observations.times).tobytes() != times.tobytes():
        raise WorldRefused("the run's observation times are not its accepted times")
    return result, grid


def torque_changes(result):
    """[(time, torque)]: the torque from time 0 and each change, read from the definition the
    run used, each change's time the run's own accepted time (the same float64 number)."""
    controls = result.spec.to_dict()["experiment"].get("rotor_controls", [])
    entry = next((item for item in controls if item.get("rotor_id") == ROTOR), None)
    if entry is None or "lock" in entry or len(controls) != 1:
        raise WorldRefused("the world schedules one rotor's torque and no lock")
    times, out = np.asarray(result.times), []
    for k, point in enumerate(entry["torque"]):
        at = np.flatnonzero(times == point["time"])
        if len(at) != 1 or (k > 0 and not 0 < at[0] < len(times) - 1):
            raise WorldRefused(f"the change at {point['time']!r} is not a time inside the run")
        out.append((times[at[0]], float(point["torque_pN_nm"])))
    if out[0][0] != times[0]:
        raise WorldRefused("the torque's schedule starts at the run's start")
    return out


# ------------------------------------------------------------------ what the package says


def detail(step, drag):
    """The view's three declarations of detail (SPECIFICATION.md, section 10.3). The rotor's
    physical approximation names the pieces its `model` sentence names, the model and the kind,
    each with its role (revision 2.0, step 8; MODELLED_PARTS.md), and the drag as it ran, with
    where it comes from. The driver's sources name no law of the rotor's own: its route law and its
    solvers are the tissue's, not the rotor's, and are not named here."""
    tracks = ["rotor-angle", "rotor-speed", "rotor-work", "rotor-heat"]
    physical = {
        "id": "overdamped-rotor",
        "applies_to": {"tracks": tracks},
        "says": (
            "The rotor turns with no inertia and no thermal motion: its speed is the torque on it "
            "over its drag, so a free rotor's speed is the outside torque over the drag, exact "
            "within a step."
        ),
        "model": f"{MODEL} with {KIND}: the overdamped rotor of FR-61 and FR-62",
        "equations": "drag x speed = population torque + outside torque; d angle / dt = speed",
        "resolved": ["The rotor's unwrapped angle", "Its speed", "The work and the heat"],
        "eliminated": ["The rotor's inertia", "Its thermal motion"],
        "assumptions": ["A free rotor: no population turns it", "A constant drag"],
        "validity": "Speeds at which the drag dominates inertia; a development run, not judged",
        "evidence": "The engine's own checks of the run (the rotor's energy and turns ledgers)",
        "pieces": [{"id": MODEL, "role": "model"}, {"id": KIND, "role": "kind"}],
        "parameters": [
            {
                "parameter_id": "drag_pN_nm_s_per_rad",
                "value": drag,
                "source": (
                    "The driver's own setting of the arm (ARMS in "
                    "validation/spatial_replay/m0_rotor.py): one drag, and twice that drag"
                ),
            }
        ],
    }
    kept = [
        {
            "id": "every-step",
            "applies_to": "run",
            "says": (
                f"Every accepted step of {step:g} s is saved, computed and stored in 64-bit "
                "numbers, and the mechanics are cut at each change of the torque."
            ),
            "sampling": "Every accepted step, with a left-limit sample at each change",
            "precision": "Computed and stored as float64",
            "interpolation": (
                "The angle and the totals change at a constant rate within a step; the speed "
                "and the torque are held from one sample to the next"
            ),
        },
        {
            "id": "speed-at-changes",
            "applies_to": {"tracks": ["rotor-speed"]},
            "says": (
                "The run saves one row at a change of the torque, holding the speed of the step "
                "that starts there. The speed just before a change has no saved value: its "
                "left-limit sample is masked and never filled in."
            ),
            "sampling": "One saved row at each change, given to the later segment",
        },
    ]
    drawn = [
        {
            "id": "rotor-drawn",
            "applies_to": {"representations": ["rotor-shaft", "rotor-mark"]},
            "says": (
                "The rotor is drawn as a plain capsule with a mark, turned by its recorded "
                "angle about an axis chosen for the picture. Their sizes and the axis are the "
                "picture's own: the model has no geometry."
            ),
            "primitive": "A capsule and a marker",
            "magnification": "None stated: the sizes are chosen for the picture",
            "context_only": False,
        }
    ]
    return {
        "physical_approximation": [physical],
        "recording_reduction": kept,
        "rendering_representation": drawn,
    }


def view_of(times, drag):
    """The view's own sections of one arm (the recorder writes its streams, tracks and events)."""
    words = {
        "positive": "counter-clockwise in the picture",
        "negative": "clockwise in the picture",
        "seen_from": "the positive end of the drawn axis, a convention of the picture",
    }
    frame = {
        "frame_id": "rotor-frame",
        "parent_frame_id": "world",
        "phase_attachment": {
            "track_id": "rotor-angle",
            "axis_in_mount": [0.0, 0.0, 1.0],
            "mount": IDENTITY,
            "rest": IDENTITY,
        },
        "origin": ILLUSTRATIVE,
    }
    rotor = {
        "id": ROTOR,
        "label": "Rotor",
        "type": "cells.rotor",
        "instance_kind": "individual",
        "lifetime": {"birth_s": None, "death_s": None},
        "frame_id": "rotor-frame",
    }
    shaft = {
        "representation_id": "rotor-shaft",
        "entity_id": ROTOR,
        "frame_id": "rotor-frame",
        "kind": "capsule",
        "axis": [0.0, 0.0, 1.0],
        "length": 12.0,
        "radius": 1.5,
        "origin": ILLUSTRATIVE,
    }
    mark = {
        "representation_id": "rotor-mark",
        "entity_id": ROTOR,
        "frame_id": "rotor-frame",
        "kind": "marker",
        "position": [4.0, 0.0, 0.0],
        "origin": ILLUSTRATIVE,
    }
    start, end = float(times[0]), float(times[-1])
    return {
        "time": {
            "origin": "The run's start, the engine's time zero",
            "start_s": start,
            "end_s": end,
        },
        "completion": {"status": "complete", "valid_intervals": [{"start_s": start, "end_s": end}]},
        "coordinates": {"handedness": "right", "length_unit": "nm", "quaternion_order": "xyzw"},
        "frames": [frame],
        "entities": [rotor],
        "relationships": [],
        "representations": [shaft, mark],
        "provenance": {"model": MODEL, "kind": KIND},
        "unavailable": [
            {
                "what": "The rotor's place, axis and handedness in space",
                "reason": (
                    "The model turns the rotor in one dimension and has no geometry: the frame, "
                    "the axis and the shapes are drawn for the picture."
                ),
            },
            {
                "what": "The speed just before each change of the torque",
                "reason": "The run saved one row at each change, the speed of the step after it.",
            },
        ],
        "detail": detail(float(np.max(np.diff(times))), drag),
    }, words


def recorded_run(run_id, drag, result, manifest_sha256):
    """The recorder's run of one arm: its streams, tracks and events from the result's arrays."""
    times = np.asarray(result.times)
    changes = torque_changes(result)
    cuts = tuple(t for t, _ in changes[1:])
    step = float(np.max(np.diff(times)))
    view, words = view_of(times, drag)
    history, observed = result.history, result.observations

    def track(track_id, label, meaning, unit, role, sign, values, policy, at="same", **more):
        fields = {
            "track_id": track_id,
            "kind": "quantity",
            "label": label,
            "entity_ids": [ROTOR],
            "stream_id": "mechanics",
            "quantity": {"meaning": meaning, "unit": unit, "role": role, "sign": sign},
            "origin": SIMULATED,
            **more,
        }
        return rec.Track(fields, {"value": np.asarray(values)}, policy, at)

    steady = {"max_gap_s": step}
    linear = {
        "value": "linear",
        **steady,
        "basis": "The speed is constant within a step, so a total changes at a constant rate",
    }
    held = {
        "value": "hold",
        "basis": "A free rotor's speed is the outside torque over its drag: constant within a step",
    }
    angle = rec.Track(
        {
            "track_id": "rotor-angle",
            "kind": "phase",
            "label": "Rotor angle",
            "entity_ids": [ROTOR],
            "unit": "rad",
            "unwrapped": True,
            "stream_id": "mechanics",
            "direction_words": words,
            "zero_definition": "The rotor's angle at the run's start: the engine starts it at 0",
            "origin": {**SIMULATED, "says": "The engine's rotor_angle_rad, unwrapped."},
        },
        {"value": np.asarray(history.rotor_angle_rad)},
        {
            "value": "phase_linear",
            **steady,
            "basis": "The speed is constant within a step, so the angle changes at a constant rate",
        },
    )
    sign = "Positive where the angle rises"
    tracks = [
        angle,
        track(
            "rotor-speed",
            "Angular speed",
            "The rotor's angular speed, the engine's readout rotor_speed_rad_s",
            "rad/s",
            "rate",
            sign,
            observed.rotor_speed_rad_s,
            held,
            "after",
        ),
        track(
            "rotor-work",
            "Work of the outside torque",
            "The work the outside agent's torque has done on the rotor since the start "
            "(rotor_external_work_pJ)",
            "pJ",
            "cumulative",
            "Positive where the torque does work on the rotor",
            history.rotor_external_work_pJ,
            linear,
        ),
        track(
            "rotor-heat",
            "Heat of the drag",
            "The energy the drag has turned to heat since the start (rotor_dissipated_energy_pJ)",
            "pJ",
            "cumulative",
            "Never negative",
            history.rotor_dissipated_energy_pJ,
            linear,
        ),
    ]
    control_times = np.array([t for t, _ in changes] + [times[-1]], dtype=np.float64)
    control_values = np.array([[v] for _, v in changes] + [[changes[-1][1]]], dtype=np.float64)
    tracks.append(
        rec.Track(
            {
                "track_id": "rotor-torque",
                "kind": "quantity",
                "label": "Outside torque",
                "entity_ids": [ROTOR],
                "stream_id": "control",
                "quantity": {
                    "meaning": "The torque the outside agent applies to the rotor",
                    "unit": "pN nm",
                    "role": "state",
                    "sign": sign,
                },
                "origin": PRESCRIBED,
            },
            {"value": control_values},
            {"value": "hold", "basis": "The schedule is piecewise constant and right-continuous"},
        )
    )
    breaks = [
        {"track_id": "rotor-angle", "continuous": True},
        {"track_id": "rotor-speed", "continuous": False},
        {"track_id": "rotor-work", "continuous": True},
        {"track_id": "rotor-heat", "continuous": True},
        {"track_id": "rotor-torque", "continuous": False},
    ]
    events = []
    for k, ((at, value), (_, before)) in enumerate(zip(changes[1:], changes, strict=False)):
        if value == 0.0:
            label = "The torque is taken away"
        elif value * before < 0:
            label = "The torque is reversed"
        else:
            label = f"The torque is set to {value:g} pN nm"
        events.append(
            {
                "event_id": f"torque-{k + 1}",
                "kind": "cells.control_set",
                "label": label,
                "timing": {"kind": "exact", "time_s": float(at), "sequence": 0},
                "entity_ids": [ROTOR],
                "origin": PRESCRIBED,
                "state_change": {
                    "control": "rotor_torque_pN_nm",
                    "rotor_id": ROTOR,
                    "unit": "pN nm",
                    "from": before,
                    "to": value,
                },
                "continuity": breaks,
                "source_resolution_s": step,
            }
        )
    streams = (
        rec.Stream("mechanics", "The rotor, every accepted step", times, cuts),
        rec.Stream("control", "The outside torque, at each change and at the end", control_times),
    )
    evidence = {
        "identities": {
            "model": MODEL,
            "kind": KIND,
            "definition_sha256": result.spec.fingerprint,
            "run_manifest_sha256": manifest_sha256,
            "solver": result.spec.execution.solver,
            "precision": result.spec.execution.precision,
            "backend": result.spec.execution.backend,
            "jit": result.spec.execution.jit,
        },
        "validation": {
            "judged": False,
            "says": "A development run: no criterion was set and nothing is judged.",
        },
    }
    # The run's parameters, each declared in the package (PARAMETERS). The schedule of the torque
    # is no parameter's value: it is a list, and the package holds it as the torque's track and
    # its events.
    parameters = {"drag_pN_nm_s_per_rad": drag, "step_s": step, "end_s": float(times[-1])}
    return rec.Run(
        run_id,
        run_id,
        f"Drag {drag:g} pN nm s/rad",
        view,
        streams,
        tuple(tracks),
        tuple(events),
        evidence,
        parameters,
    )


EXPERIMENT = {
    "id": "m0-free-rotor",
    "title": "A free rotor under a torque set, reversed and taken away",
    "question": "How does a free overdamped rotor turn under an outside torque, at two drags?",
    "description": (
        "One free rotor of the engine's transporter kind, with no inertia, is turned by an "
        "outside torque that is set, reversed and taken away, at one drag and at twice that drag. "
        "A development run of the spatial replay's first slice: it makes no claim."
    ),
    "status": STATUS,
    "judgement": {"judged": False},
}
SUBJECTS = [{"id": "free-rotor", "label": "A free overdamped rotor of the engine's model"}]
# The parameters a run gives (the contract's revision 2.0, step 2: each declared once).
PARAMETERS = [
    {"parameter_id": "drag_pN_nm_s_per_rad", "label": "Drag on the rotor", "unit": "pN nm s/rad"},
    {"parameter_id": "step_s", "label": "Time step", "unit": "s"},
    {"parameter_id": "end_s", "label": "End of the run", "unit": "s"},
]


def comparison(arms):
    """What the package says of its arms, from the arms it holds: the same world at one drag and
    at twice that drag (MILESTONE_0.md: "The second arm: the same world at twice the drag"). Neither
    arm is called a control there, so they are stated as a sweep over the drag, the one parameter
    they differ in, and not as a control. With fewer than two arms it states none."""
    if len(arms) < 2:
        return []
    drags = " and ".join(f"{drag:g}" for _, drag, _, _ in arms)
    return [
        {
            "comparison_id": "across-the-drag",
            "kind": "sweep",
            "label": "At one drag and at twice that drag",
            "says": (
                "The same free rotor under the same schedule of the outside torque, at the drags "
                f"{drags} pN nm s/rad: with no inertia the speed is the torque over the drag."
            ),
            "cases": [run_id for run_id, _, _, _ in arms],
            "parameter_ids": ["drag_pN_nm_s_per_rad"],
        }
    ]


def record(out, results, *, created_utc, source=None):
    """The source package of the arms at OUT/package: [(run id, drag, result, manifest digest)]."""
    runs = [recorded_run(*arm) for arm in results]
    provenance = {
        "says": "Recorded by validation/spatial_replay/m0_rotor.py from the engine's own run files",
        "model": MODEL,
        "kind": KIND,
    }
    return rec.write(
        Path(out) / "package",
        experiment=EXPERIMENT,
        subjects=SUBJECTS,
        runs=runs,
        provenance=provenance,
        created_utc=created_utc,
        licence=LICENCE,
        visibility=VISIBILITY,
        source=source,
        parameters=PARAMETERS,
        comparisons=comparison(results),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path, help="a folder that does not exist yet")
    parser.add_argument("--no-jit", action="store_true", help="run eagerly (slow: minutes a run)")
    parser.add_argument("--created-utc", help="the package's created_utc (default: now)")
    args = parser.parse_args(argv)
    import jax

    jax.config.update("jax_enable_x64", True)
    if args.out.exists():
        print(f"{args.out} is there already: nothing is written over", file=sys.stderr)
        return 2
    created = args.created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    arms, seconds = [], {}
    for run_id, drag in ARMS:
        began = time.perf_counter()
        result, _ = run_arm(drag, jit=not args.no_jit)
        seconds[run_id] = time.perf_counter() - began
        folder = args.out / "engine" / run_id
        io.write_run(folder, result, provenance={"operation": "fresh", "driver": "m0_rotor"})
        digest = hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()
        arms.append((run_id, drag, result, digest))
    began = time.perf_counter()
    report = record(args.out, arms, created_utc=created, source=rec.engine_source())
    seconds["record"] = time.perf_counter() - began
    package = args.out / "package"
    size = sum(p.stat().st_size for p in package.rglob("*") if p.is_file())
    summary = {
        "readable": report["readable"],
        "steps": {run_id: len(result.times) - 1 for run_id, _, result, _ in arms},
        "seconds": {key: round(value, 3) for key, value in seconds.items()},
        "package_bytes": size,
        "frozen_snapshot": rec.engine_source() is not None,
    }
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
