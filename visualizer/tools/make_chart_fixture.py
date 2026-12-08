#!/usr/bin/env python3
"""Write a source package for the charts' tests, checks and measurements: long series, several parts, and categories.

    python3 -I tools/make_chart_fixture.py OUT [--samples N] [--name NAME] [--stock]

It is no conformance fixture, and is not in the fixture tool's list: it is made with that tool's own functions
(tools/make_replay_fixtures.py), as a test makes a package of its own, so that it carries the same words: every number
is invented, the package says so (`example`), and nothing in it is a result. No engine runs. The same arguments give
the same bytes. Pack it with tools/pack_replay.py.

Two runs of four seconds, of a wheel on a body with five parts beside it. N is the number of samples of the fast
stream, 2,049 unless given (an odd number, so that the middle of the run is a sample). Every number follows a rule that
can be worked by hand:

  the fast stream, N samples, t = n * 4 / (N - 1):
    the wheel's angle     an unwrapped angle: f turns a second until 2 s, 2 f from then on; f is 3 in the first run
                          and 5 in the second. The change is an exact event, and the angle is continuous there.
    a level               sin(2 pi t / 4), but for one sample, number (N - 1) // 3 + 1, which is 50 (25 in the second
                          run): a spike of one sample
    a total               4 t in the first run, 8 t in the second: a cumulative quantity
    the wheel's mode      a category held from sample to sample: "low" and "high" by turns, three samples each
  the slow stream, 65 samples, 1/16 s apart:
    each part's state     one track of five parts, a category held from sample to sample: part p (0 to 4) is in state
                          ((n + p) // (4 + p)) % 3 at sample n, of "idle", "busy" and "spent"
    the first part's load a number held from sample to sample: n // 6 at sample n
  the gate's stream, 1/16 s apart, cut where the gate opens (1.5 s in the first run, 2 s in the second):
    the gate              a category, "shut" until the gate opens and "open" from then on. Its opening is an exact
                          event that breaks the track: the stream's first segment ends in a left-limit sample, the
                          state just before the opening.

With --stock the package is another, "busy-stock" unless named, with two things more, for the rules the charts hold of
them. Without it the package is as it always was, byte for byte.

    the stock             on the slow stream, one quantity that lists three members, "Bolts", "Nuts" and "Washers"
                          (bolts, nuts, washers), of the first two parts, held from sample to sample: part p (0, 1) has
                          (n + 4 p) // (8 (m + 1)) of member m (0, 1, 2) at sample n. So the first part's bolts are
                          n // 8, one more every half second, and the second part's a quarter of a second earlier.
    the total             in the second run it is kept at its saved samples only (sample_only): it has no value
                          between two of them, and nothing is worked out of it there.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_replay_fixtures as F  # noqa: E402

LENGTH = 4.0
SLOW = 1.0 / 16.0
PARTS = 5
STATES = {"0": "idle", "1": "busy", "2": "spent"}
RUNS = (("slow-wheel", "slow", "Three turns a second", 3.0, 50.0, 4.0, 24), ("fast-wheel", "fast", "Five turns a second", 5.0, 25.0, 8.0, 32))
# With --stock: the stock's members, and the parts that have one.
STOCK = [{"member_id": "bolts", "label": "Bolts"}, {"member_id": "nuts", "label": "Nuts"}, {"member_id": "washers", "label": "Washers"}]
STOCKED = 2


def write(out, samples=2049, name=None, stock=False):
    if samples < 9 or samples % 2 == 0:
        raise SystemExit("--samples is an odd number of at least 9, so that the middle of the run is a sample")
    name = name or ("busy-stock" if stock else "busy-parts")
    folder, runs = Path(out) / name, []
    dt, middle, spike = LENGTH / (samples - 1), (samples - 1) // 2, (samples - 1) // 3 + 1
    capabilities = ["raw_binary@1", "phase_attachment@1", "entity_quantity@1", "events@1"] + (["quantity_members@1"] if stock else [])
    for run_id, case_id, label, turns, height, rate, gate in RUNS:
        arrays = F.Arrays(run_id)
        times = [n * dt for n in range(samples)]
        half = times[middle]
        one = {"entity": ["shaft-0"]}
        arrays.add("fast-time", "float64", ["sample"], [samples], times, times=times)
        arrays.add("angle-values", "float64", ["sample", "entity"], [samples, 1], [2.0 * math.pi * turns * (t if n <= middle else half + 2.0 * (t - half)) for n, t in enumerate(times)], index_maps=one, times=times)
        arrays.add("level-values", "float64", ["sample", "entity"], [samples, 1], [height if n == spike else math.sin(2.0 * math.pi * t / LENGTH) for n, t in enumerate(times)], index_maps=one, times=times)
        arrays.add("total-values", "float64", ["sample", "entity"], [samples, 1], [rate * t for t in times], index_maps=one, times=times)
        arrays.add("mode-values", "uint8", ["sample", "entity"], [samples, 1], [(n // 3) % 2 for n in range(samples)], index_maps=one, times=times)
        steps = int(round(LENGTH / SLOW)) + 1
        slow = [n * SLOW for n in range(steps)]
        ids = [f"part-{p}" for p in range(PARTS)]
        arrays.add("slow-time", "float64", ["sample"], [steps], slow, times=slow)
        arrays.add("state-values", "uint8", ["sample", "entity"], [steps, PARTS], [((n + p) // (4 + p)) % 3 for n in range(steps) for p in range(PARTS)], index_maps={"entity": ids}, times=slow)
        arrays.add("load-values", "float64", ["sample", "entity"], [steps, 1], [float(n // 6) for n in range(steps)], index_maps={"entity": ["part-0"]}, times=slow)
        if stock:
            arrays.add("stock-values", "float64", ["sample", "entity", "member"], [steps, STOCKED, len(STOCK)], [float((n + 4 * p) // (8 * (m + 1))) for n in range(steps) for p in range(STOCKED) for m in range(len(STOCK))], index_maps={"entity": ids[:STOCKED]}, times=slow)
        segments, times_of = F.cut_stream(arrays, "gate", (range(0, gate + 1), range(gate, steps)), SLOW)
        gates = []
        for g, cut in enumerate(times_of):
            key = arrays.add(f"gate-values-s{g}", "uint8", ["sample", "entity"], [len(cut), 1], [g] * len(cut), index_maps={"entity": ["body-0"]}, times=cut)
            gates.append({"segment_id": f"s{g}", "arrays": {"value": key}, "interpolation": {"value": "hold"}})
        frames, entities, shapes = F.shaft_on_body("wheel-angle")
        entities += [{"id": part, "label": f"Part {p + 1}", "type": "example.part", "instance_kind": "individual", "lifetime": F.ALWAYS} for p, part in enumerate(ids)]
        shapes += [{"representation_id": f"{part}-mark", "entity_id": part, "frame_id": "body-frame", "kind": "marker", "position": [-12.0 + 6.0 * p, 12.0, 0.0], "origin": F.DRAWN} for p, part in enumerate(ids)]
        whole = {"start_s": 0.0, "end_s": LENGTH, "end_inclusive": True}
        fast = lambda key, how: [{"segment_id": "s0", "arrays": {"value": key}, "interpolation": {"value": how, "max_gap_s": dt, "basis": "Invented: a constant rate between samples"} if how not in ("hold", "sample_only") else {"value": how}}]  # noqa: E731
        # With --stock the second run's total is kept at its saved samples only.
        total = "sample_only" if stock and run_id == RUNS[1][0] else "linear"
        events = [
            {"event_id": "gate-opened", "kind": "example.gate_opened", "label": "The gate opens", "timing": {"kind": "exact", "time_s": gate * SLOW, "sequence": 0}, "entity_ids": ["body-0"], "origin": F.SET, "state_change": {"from": "shut", "to": "open"}, "continuity": [{"track_id": "gate-state", "continuous": False}], "source_resolution_s": SLOW},
            {"event_id": "wheel-quickened", "kind": "example.wheel_quickened", "label": "The wheel turns twice as fast", "timing": {"kind": "exact", "time_s": half, "sequence": 1}, "entity_ids": ["shaft-0"], "origin": F.SET, "continuity": [{"track_id": "wheel-angle", "continuous": True}], "source_resolution_s": dt},
        ]
        view = F.view_of(
            run_id,
            0.0,
            LENGTH,
            capabilities=capabilities,
            detail=F.invented("A wheel turns at a set rate that doubles half way; a level, a total, a mode, five parts' states and a gate follow rules written in the tool that made them."),
            frames=frames,
            entities=entities,
            shapes=shapes,
            relationships=[{"kind": "part_of", "from": "shaft-0", "to": "body-0", "intervals": [{"start_s": 0.0, "end_s": None}]}],
            streams=[
                {"stream_id": "fast", "label": "Every fast sample", "segments": [{"segment_id": "s0", "support": whole, "time": "fast-time"}]},
                {"stream_id": "slow", "label": "Every 1/16 s", "segments": [{"segment_id": "s0", "support": whole, "time": "slow-time"}]},
                {"stream_id": "gate", "label": "The gate, every 1/16 s", "segments": segments},
            ],
            tracks=[
                F.phase_track("wheel-angle", "fast", fast("angle-values", "phase_linear")),
                F.quantity_track("wheel-level", "fast", "A level", "An invented level: a slow wave with one sample that leaps", "pN", "state", fast("level-values", "linear")),
                F.quantity_track("wheel-total", "fast", "A total", "An invented total since the start, rising at a set rate", "pN nm", "cumulative", fast("total-values", total)),
                F.quantity_track("wheel-mode", "fast", "The wheel's mode", "An invented mode, low and high by turns", "1", "categorical", fast("mode-values", "hold"), origin=F.SET, categories={"0": "low", "1": "high"}),
                {"track_id": "part-state", "kind": "quantity", "label": "State", "entity_ids": ids, "stream_id": "slow", "quantity": {"meaning": "An invented state of each part: idle, busy or spent", "unit": "1", "role": "categorical", "categories": STATES}, "segments": [{"segment_id": "s0", "arrays": {"value": "state-values"}, "interpolation": {"value": "hold"}}], "origin": F.SET},
                F.quantity_track("part-load", "slow", "Load of the first part", "An invented load, one more every six samples", "1", "state", [{"segment_id": "s0", "arrays": {"value": "load-values"}, "interpolation": {"value": "hold"}}], entity="part-0"),
                F.quantity_track("gate-state", "gate", "The gate", "An invented gate: shut until it opens", "1", "categorical", gates, entity="body-0", origin=F.SET, categories={"0": "shut", "1": "open"}),
            ]
            + ([{"track_id": "part-stock", "kind": "quantity", "label": "Stock", "entity_ids": ids[:STOCKED], "stream_id": "slow", "quantity": {"meaning": "An invented stock of bolts, nuts and washers in each of the first two parts", "unit": "1", "role": "state", "members": STOCK}, "segments": [{"segment_id": "s0", "arrays": {"value": "stock-values"}, "interpolation": {"value": "hold"}}], "origin": F.INVENTED}] if stock else []),
            events=events,
        )
        F.write_run(folder, run_id, view, arrays)
        runs.append(F.run_entry(run_id, case_id, label, {"turns_per_s": turns, "samples": samples, "gate_opens_s": gate * SLOW}))
    F.write_json(
        folder / F.C.MANIFEST_FILE,
        F.manifest(
            {"id": name, "title": "Busy parts, with a stock (a test's own package for the charts)" if stock else "Busy parts (a test's own package for the charts)", "question": "Are long series, several parts and their states charted as they were saved?", "description": "An invented wheel, level, total and mode saved at many samples, five invented parts with states, and a gate that opens." + (" Two parts have a stock of three things, and one run keeps its total at its saved samples only." if stock else "") + " Nothing here is a result."},
            [{"id": "subject-0", "label": "An invented wheel with five invented parts"}],
            runs,
            capabilities,
        ),
    )
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out")
    parser.add_argument("--samples", type=int, default=2049)
    parser.add_argument("--name", default=None)
    parser.add_argument("--stock", action="store_true")
    args = parser.parse_args(argv)
    print(write(args.out, args.samples, args.name, args.stock))


if __name__ == "__main__":
    main()
