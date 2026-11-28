"""The judge's command line (see the package docstring)."""

import argparse
import json
import os
import sys

from . import VERSION, notes, readings, reference as R, sjson, table, verdict, world


def load_inputs(path, invented=False, pairs=None):
    loaded = sjson.load(path, literals=True)  # amendment 7, item 7: each number keeps its literal
    if not loaded.ok:
        raise SystemExit("the inputs file %s is not strict JSON: %s" % (path, loaded.error or loaded.dups[:3]))
    registry = world.Registry(loaded.obj, pairs=pairs, invented=invented)
    return registry, loaded.sha256


def run_c0(registry, inputs_sha256, references, arms, invented_registry=None, invented_sha256=None):
    """C0 (CRITERIA §4, amendment 5 C15): reference_invented.json first, then each reference file."""
    from .plants import registered_places, SPEC
    refs = {}
    if invented_registry is not None:
        ref = R.Reference(os.path.join(references, R.file_name(0)), 0)
        R.c0_file(invented_registry, ref, invented_sha256)
        refs[0] = ref
    places = registered_places(registry) if registry is not None and not registry.invented else []
    for arm in arms:
        ref = R.Reference(os.path.join(references, R.file_name(arm)), arm)
        mine = [p for p in places if SPEC[p[0]]["arm"] == arm]
        R.c0_file(registry, ref, inputs_sha256, plant_places=mine)
        refs[arm] = ref
    return refs


def c0_report(refs, names_only):
    lines, ok = [], True
    for arm, ref in sorted(refs.items()):
        for name, passed in ref.checks:
            lines.append("%s %s" % ("PASS" if passed else "FAIL", name))
        if not names_only:
            lines.extend("  fault: %s" % f for f in ref.faults)
        ok = ok and ref.ok
    lines.append("C0: %s" % ("every file passes" if ok else "a file is refused"))
    return "\n".join(lines), ok


def score_files(phase, inputs, references, note_path, map_path, tables, invented_inputs=None, retry_owed_path=None,
                sample_hashes_path=None, not_judged_path=None, phase1_verdict_path=None, out=None, retry_out=None,
                quiet=False, rehearsal_record_path=None):
    """C0 on the references, then the phase's tables (amendment 5, C15). Returns (code, record).

    A refused strings note or takeover map no longer stops the judge (amendment 7, item 2): it refuses every run or
    pair it binds, whose readouts and digests are still judged, a fail standing. ``sample_hashes_path`` is one of
    the lead's notes of the format sample's sha256s, or a list of both (amendment 7, items 3 and 9)."""
    say = (lambda *a, **k: None) if quiet else print
    note = notes.Note(note_path)
    if note.faults:
        say("the strings note is refused (amendment 7, item 2): %s" % "; ".join(note.faults), file=sys.stderr)
    invented = phase == 0
    registry, sha = load_inputs(inputs, invented=invented, pairs=list(note.pairs))
    inv_registry, inv_sha = (load_inputs(invented_inputs, invented=True) if invented_inputs and not invented
                             else (None, None))
    if invented:
        refs = run_c0(None, None, references, [], registry, sha)
    else:
        arms = (1, 2, 3, 4, 5) if phase == 1 else (6,)
        refs = run_c0(registry, sha, references, arms, inv_registry, inv_sha)
        refs.pop(0, None)
    text, _ok = c0_report(refs, names_only=True)
    say(text)
    phase_names = [n for n, r in registry.runs.items() if r.arm in {0: range(1, 8), 1: (1, 2, 3, 4, 5, 7),
                                                                     2: (6,)}[phase]]
    note_faults = note.check_runs(registry, phase_names, arms_with_heat_ids=(1, 2, 3, 4, 5, 6))
    if set(note.pairs) != set(registry.pairs) and phase != 2:
        note_faults.append("the note's pairs are not the registration's")
    if note_faults:
        note.refused.extend(note_faults)  # amendment 7, item 2: refused, every run it binds refused and judged
        say("the strings note departs from the registration, and is refused: %s" % "; ".join(note_faults),
            file=sys.stderr)
    takeover_map = notes.Map(map_path) if map_path else None
    if takeover_map is not None and takeover_map.faults:
        say("the takeover map is refused, and every pair it binds with it (amendment 7, item 2): %s"
            % "; ".join(takeover_map.faults), file=sys.stderr)
    retry_owed = None
    if retry_owed_path:
        retry_owed, owed_faults, _sha = notes.read_retry_owed(retry_owed_path, 1 if phase in (0, 1) else 2)
        if owed_faults:
            say("retry_owed.json is refused: %s" % "; ".join(owed_faults), file=sys.stderr)
            return 2, None
    sample_paths = [sample_hashes_path] if isinstance(sample_hashes_path, str) else list(sample_hashes_path or [])
    sample_hashes, sample_faults = [], []
    for path in sample_paths:
        hashes, faults = notes.read_sample_note(path)  # amendment 7, item 9: a malformed line is said, not dropped
        sample_hashes.extend(hashes.values())
        sample_faults.extend("%s: %s" % (os.path.basename(path), f) for f in faults)
    for fault in sample_faults:
        say("the lead's note of the format sample: %s" % fault, file=sys.stderr)
    not_judged, not_judged_faults = notes.read_not_judged(not_judged_path)  # amendment 7, item 11
    for fault in not_judged_faults:
        say(fault, file=sys.stderr)
    rehearsal_record = None
    if rehearsal_record_path:
        loaded = sjson.load(rehearsal_record_path)
        rehearsal_record = loaded.obj if loaded.ok and isinstance(loaded.obj, dict) else None
    phase1_lines = None
    if phase1_verdict_path:
        loaded = sjson.load(phase1_verdict_path)
        phase1_lines = ((loaded.obj or {}).get("requests") or {}).get("FR-57", {}).get("lines")
    record = verdict.judge(registry, refs, note, takeover_map, tables, phase, sample_hashes, retry_owed,
                           not_judged, invented=invented, phase1_lines=phase1_lines, inputs_sha256=sha,
                           rehearsal_record=rehearsal_record)
    record["strings_note"] = {"refused": list(note.refused)}
    record["sample_notes"] = {"read": [os.path.basename(p) for p in sample_paths], "faults": sample_faults}
    record["takeover_map"] = {"refused": list(takeover_map.faults) if takeover_map is not None else None}
    if not_judged_path:
        record["phase2_note"] = {"faults": not_judged_faults, "citations": ["%s rests on %s" % ("|".join(a), "|".join(b))
                                                                            for a, b in not_judged]}
    if out:
        with open(out, "wb") as handle:
            handle.write(sjson.dump_record(record))
    if retry_owed is None and retry_out:
        notes.write_retry_owed(retry_out, 1 if phase in (0, 1) else 2, record["retry_owed"])
    return 0, record


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m validation.liquid_routing.judge", description=VERSION)
    sub = parser.add_subparsers(dest="command", required=True)
    c0 = sub.add_parser("c0", help="C0 on the references (CRITERIA §4)")
    c0.add_argument("--inputs", required=True)
    c0.add_argument("--invented-inputs")
    c0.add_argument("--references", required=True)
    c0.add_argument("--arms", default="1,2,3,4,5,6")
    c0.add_argument("--names-only", action="store_true", help="names and pass or fail only (C15's dry run)")
    sample = sub.add_parser("sample", help="the format sample, structure only (TABLE §4)")
    sample.add_argument("--root", help="the sample's root, validation/liquid_routing/format_sample/ (amendment 7, "
                                       "item 9); its table folders are read unless --folders names them")
    sample.add_argument("--folders", nargs="*", default=[])
    sample.add_argument("--sample-note", help="FORMAT-SAMPLE-SHA256SUMS-<date>: every line recomputed against --root")
    sample.add_argument("--map", nargs="*", default=[])
    sample.add_argument("--note", nargs="*", default=[])
    sample.add_argument("--out")
    score = sub.add_parser("score", help="judge a phase's tables")
    score.add_argument("--phase", type=int, choices=(0, 1, 2), required=True)
    score.add_argument("--inputs", required=True)
    score.add_argument("--invented-inputs")
    score.add_argument("--references", required=True)
    score.add_argument("--note", required=True)
    score.add_argument("--map")
    score.add_argument("--tables", nargs="+", required=True)
    score.add_argument("--retry-owed", help="the first pass's retry_owed.json, for the pass after the retry")
    score.add_argument("--retry-out", help="where the first pass writes retry_owed.json")
    score.add_argument("--sample-hashes", nargs="*", default=[],
                       help="the lead's two notes of the format sample's sha256s (amendment 7, items 3 and 9)")
    score.add_argument("--not-judged", help="phase 2: phase2_not_judged.json, the lead's note (V4; amendment 7, "
                                            "item 11)")
    score.add_argument("--rehearsal-record", help="phase 2: the repeated rehearsal's record, which confirms each "
                                                  "citation of --not-judged (amendment 7, item 11)")
    score.add_argument("--phase1-verdict", help="phase 2: phase 1's final record, for FR-57's two other lines")
    score.add_argument("--out", required=True)
    sub.add_parser("selftest", help="the judge's synthetic checks")
    sub.add_parser("readings", help="the open readings")
    args = parser.parse_args(argv)

    if args.command == "readings":
        for row in readings.table():
            print("%s: %s\n    %s" % (row["id"], row["reading"], row["why"]))
        return 0
    if args.command == "selftest":
        from . import selftest
        return selftest.main()
    if args.command == "c0":
        registry, sha = load_inputs(args.inputs)
        inv_registry, inv_sha = (load_inputs(args.invented_inputs, invented=True) if args.invented_inputs
                                 else (None, None))
        arms = [int(a) for a in args.arms.split(",") if a]
        refs = run_c0(registry, sha, args.references, arms, inv_registry, inv_sha)
        text, ok = c0_report(refs, args.names_only)
        print(text)
        return 0 if ok else 1
    if args.command == "sample":
        folders = list(args.folders)
        if args.root and not folders:
            folders = sorted(os.path.join(args.root, name) for name in os.listdir(args.root)
                             if os.path.isdir(os.path.join(args.root, name)) and table.table_names(
                                 os.path.join(args.root, name)))
        report = table.structure_report(folders, None)
        if args.sample_note:
            if not args.root:
                raise SystemExit("--sample-note needs --root: its paths are relative to the sample's root")
            for what in notes.check_sample_note(args.root, args.sample_note):
                report["departures"].append({"file": os.path.basename(args.sample_note), "run": None, "key": "",
                                             "what": what})
        for path in args.map:
            m = notes.Map(path)
            report.setdefault("layouts", {})[path] = {"kind": "takeover map", "faults": m.faults,
                                                      "pairs": {p: notes.Map.pair_problems(e, p) for p, e in
                                                                sorted((m.obj.get("pairs") or {}).items())}}
        for path in args.note:
            # L3's meaningless sample, by structure alone: its values are placeholders, so no value's meaning is read
            report.setdefault("layouts", {})[path] = {"kind": "strings note (L3), structure only",
                                                      "faults": notes.note_layout_problems(sjson.load(path))}
        text = json.dumps(report, indent=1, sort_keys=True)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as handle:
                handle.write(text + "\n")
        print(text)
        layout_faults = any(v["faults"] or any(v.get("pairs", {}).values()) for v in report.get("layouts", {}).values())
        return 0 if not report["departures"] and not layout_faults else 1
    # score
    code, record = score_files(args.phase, args.inputs, args.references, args.note, args.map, args.tables,
                               invented_inputs=args.invented_inputs, retry_owed_path=args.retry_owed,
                               sample_hashes_path=args.sample_hashes, not_judged_path=args.not_judged,
                               phase1_verdict_path=args.phase1_verdict, out=args.out, retry_out=args.retry_out,
                               rehearsal_record_path=args.rehearsal_record)
    if record is None:
        return code
    for request, value in sorted(record["requests"].items()):
        print("%s: %s" % (request, value["verdict"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
